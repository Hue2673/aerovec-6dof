/**
 * AeroEngine：内侧过渡带多维 Hermite 凸组合气动引擎与分项遥测账本。
 *
 * 严格遵守的气动红线：
 * 1. 内侧过渡带凸组合：w = w_alpha * w_beta * w_mach，C = w * C_table + (1 - w) * C_fallback；
 *    - 表核心区 w === 1：仅运行 tableModel，禁止调用或叠加 fallback；
 *    - 表外区域 w === 0：仅运行 fallbackModel，严禁对 tableModel 做表外外推；
 *    - 内侧过渡带 0 < w < 1：两模型在 FRD 体轴与同一 momentRef 下平滑混合。
 * 2. 动压 qbar = 0.5 * rho * V^2 始终使用真实空速 V（仅旋转阻尼分母使用 V_min 保护）。
 * 3. McCormick 地面效应仅作用于稳定轴 ΔCD（投影至 FRD X/Z）与俯仰 ΔCm。
 * 4. 强制力矩参考点转移：M_cg = M_ref + (r_ref - r_cg) × F_aero。
 */

import { interiorBlendWeight } from '../math/interp.js';
import { createVec3, vec3Cross, vec3Sub } from '../math/vec3.js';
import {
  createGroundEffectResult,
  evaluateGroundEffect,
  type GroundEffectConfig
} from './GroundEffect.js';
import { evaluateTotalStoreDragCd, type StoreDragSpec } from './StoreDrag.js';
import {
  type AeroEvalInput,
  type AeroSubModel,
  type AeroTelemetryLedger,
  type ReferenceGeometry,
  type TransitionWidths,
  type ValidityDomain,
  zeroBodyAeroCoeffs
} from './types.js';

export interface AeroEngineConfig {
  readonly geometry: ReferenceGeometry;
  /** 气动力矩参考点 r_ref（结构基准 FRD，m） */
  readonly momentRefM: readonly [number, number, number];
  /** 主气动模型（例如风洞查表模型） */
  readonly primaryModel: AeroSubModel;
  /** 表外与内侧过渡带兜底模型（可选；若无表有效域限制则可省略） */
  readonly fallbackModel?: AeroSubModel;
  /** 主表有效域（配置后启用内侧过渡带凸组合） */
  readonly validity?: ValidityDomain;
  /** 内侧过渡带宽度（必须位于有效域内侧末端） */
  readonly transitionWidth?: TransitionWidths;
  /** McCormick 地面效应配置（可选） */
  readonly groundEffect?: GroundEffectConfig;
  /** 可剥离外挂阻力列表（可选） */
  readonly stores?: StoreDragSpec[];
}

export class AeroEngine {
  public readonly geometry: ReferenceGeometry;
  public readonly momentRefM: Float64Array;
  public readonly stores: StoreDragSpec[];
  private readonly cfg: AeroEngineConfig;

  // 热路径预分配临时缓冲（零堆分配）
  private readonly geResult = createGroundEffectResult();
  private readonly leverTmp = createVec3();
  private readonly shiftMomentTmp = createVec3();

  constructor(config: AeroEngineConfig) {
    this.cfg = config;
    this.geometry = config.geometry;
    this.momentRefM = createVec3(
      config.momentRefM[0],
      config.momentRefM[1],
      config.momentRefM[2]
    );
    this.stores = config.stores ? config.stores.map((s) => ({ ...s })) : [];
  }

  public setStoreAttached(storeId: string, attached: boolean): boolean {
    for (let i = 0; i < this.stores.length; i++) {
      const st = this.stores[i]!;
      if (st.id === storeId) {
        st.attached = attached;
        return true;
      }
    }
    return false;
  }

  /**
   * 原地计算气动力、绕 momentRef 力矩、绕瞬时质心 M_cg 及完整分项遥测账本（零堆分配）。
   */
  public evaluate(input: AeroEvalInput, outLedger: AeroTelemetryLedger): AeroTelemetryLedger {
    const geom = this.geometry;
    const val = this.cfg.validity;
    const tw = this.cfg.transitionWidth;

    // 1. 计算内侧过渡带凸组合权重 w = w_alpha * w_beta * w_mach
    let wAlpha = 1;
    let wBeta = 1;
    let wMach = 1;
    if (val && this.cfg.fallbackModel) {
      const dA = tw ? tw.dAlphaRad : 0;
      const dB = tw ? tw.dBetaRad : 0;
      const dM = tw ? tw.dMach : 0;
      wAlpha = interiorBlendWeight(input.alphaRad, val.alphaMinRad, val.alphaMaxRad, dA);
      wBeta = interiorBlendWeight(input.betaRad, val.betaMinRad, val.betaMaxRad, dB);
      wMach = interiorBlendWeight(input.mach, val.machMin, val.machMax, dM);
    }
    const w = wAlpha * wBeta * wMach;

    outLedger.wAlpha = wAlpha;
    outLedger.wBeta = wBeta;
    outLedger.wMach = wMach;
    outLedger.tableWeight = w;

    // 2. 严格门控调用：w === 0 绝不调用 primaryModel（禁表外外推）；w === 1 绝不调用 fallbackModel（禁核心区重算）
    const tc = outLedger.tableCoeffs;
    const fc = outLedger.fallbackCoeffs;
    const bc = outLedger.blendedCoeffs;

    if (w > 0) {
      this.cfg.primaryModel.evaluateBodyCoeffs(input, tc);
      outLedger.tableEvaluated = true;
    } else {
      zeroBodyAeroCoeffs(tc);
      outLedger.tableEvaluated = false;
    }

    if (w < 1 && this.cfg.fallbackModel) {
      this.cfg.fallbackModel.evaluateBodyCoeffs(input, fc);
      outLedger.fallbackEvaluated = true;
    } else {
      zeroBodyAeroCoeffs(fc);
      outLedger.fallbackEvaluated = false;
    }

    const omw = 1 - w;
    bc.cx = w * tc.cx + omw * fc.cx;
    bc.cy = w * tc.cy + omw * fc.cy;
    bc.cz = w * tc.cz + omw * fc.cz;
    bc.cl = w * tc.cl + omw * fc.cl;
    bc.cm = w * tc.cm + omw * fc.cm;
    bc.cn = w * tc.cn + omw * fc.cn;

    // 记录当前激活数据保真度标签
    if (w >= 1) {
      outLedger.activeFidelity = this.cfg.primaryModel.fidelity;
    } else if (w <= 0 && this.cfg.fallbackModel) {
      outLedger.activeFidelity = this.cfg.fallbackModel.fidelity;
    } else {
      outLedger.activeFidelity =
        this.cfg.primaryModel.fidelity === 'wind_tunnel'
          ? 'synthetic_extension'
          : this.cfg.primaryModel.fidelity;
    }

    // 3. McCormick 地面效应（仅作用于稳定轴 ΔCD 与俯仰 ΔCm）
    const ca = Math.cos(input.alphaRad);
    const sa = Math.sin(input.alphaRad);
    // 由体轴系数提取升力系数 C_L = -CZ * cos(alpha) + CX * sin(alpha)
    const clLift = -bc.cz * ca + bc.cx * sa;
    evaluateGroundEffect(
      input.altitudeAglM,
      geom.wingSpanM,
      input.alphaRad,
      clLift,
      this.cfg.groundEffect,
      this.geResult
    );
    outLedger.groundEffectDeltaCd = this.geResult.deltaCd;
    outLedger.groundEffectDeltaCm = this.geResult.deltaCm;

    // 4. 外挂阻力增量（仅挂载状态计入）
    const storeDeltaCd = evaluateTotalStoreDragCd(input.mach, this.stores);
    outLedger.storeDragDeltaCd = storeDeltaCd;

    // 5. 合成最终 FRD 体轴系数（稳定轴 ΔCD 沿 -x_s，投影至体轴为 ΔCX = -ΔCD * cos(α), ΔCZ = -ΔCD * sin(α)）
    const totalDeltaCd = this.geResult.deltaCd + storeDeltaCd;
    const tot = outLedger.totalCoeffs;
    tot.cx = bc.cx - totalDeltaCd * ca;
    tot.cy = bc.cy;
    tot.cz = bc.cz - totalDeltaCd * sa;
    tot.cl = bc.cl;
    tot.cm = bc.cm + this.geResult.deltaCm;
    tot.cn = bc.cn;

    // 6. 动压始终使用真实空速 V
    const qbar = 0.5 * input.densityKgM3 * input.airspeedMS * input.airspeedMS;
    outLedger.dynamicPressurePa = qbar;
    const qS = qbar * geom.wingAreaM2;

    const F = outLedger.forceBodyN;
    const Mref = outLedger.momentRefNm;
    const Mcg = outLedger.momentCgNm;
    if (qS === 0) {
      F[0] = 0;
      F[1] = 0;
      F[2] = 0;
      Mref[0] = 0;
      Mref[1] = 0;
      Mref[2] = 0;
      Mcg[0] = 0;
      Mcg[1] = 0;
      Mcg[2] = 0;
      return outLedger;
    }

    F[0] = qS * tot.cx;
    F[1] = qS * tot.cy;
    F[2] = qS * tot.cz;

    Mref[0] = qS * geom.wingSpanM * tot.cl;
    Mref[1] = qS * geom.meanChordM * tot.cm;
    Mref[2] = qS * geom.wingSpanM * tot.cn;

    // 7. 强制力矩转移：M_cg = M_ref + (r_ref - r_cg) × F_aero
    vec3Sub(this.leverTmp, this.momentRefM, input.cgM);
    vec3Cross(this.shiftMomentTmp, this.leverTmp, F);
    Mcg[0] = Mref[0]! + this.shiftMomentTmp[0]!;
    Mcg[1] = Mref[1]! + this.shiftMomentTmp[1]!;
    Mcg[2] = Mref[2]! + this.shiftMomentTmp[2]!;

    return outLedger;
  }
}
