/**
 * 表外与内侧过渡带兜底模型（PostStallFallback）。
 *
 * 用途：
 * - 当状态位于风洞表内侧过渡带或超出表有效域时，提供全向（-180°~+180° 迎角/侧滑角）
 *   物理平滑的平板 + 条带气动力与饱和无量纲阻尼，避免表外外推发散；
 * - 严禁在风洞表核心区（w === 1）叠加，仅通过 AeroEngine 的凸组合权重 (1 - w) 介入。
 * - 所有输出统一在 FRD 体轴及同一 momentRef 下给出。
 */

import {
  type AeroEvalInput,
  type AeroSubModel,
  type BodyAeroCoeffs,
  type FidelityTag,
  type ReferenceGeometry
} from './types.js';

export interface AeroStripSpec {
  /** 条带气动中心相对 momentRef 的 FRD 坐标 [x, y, z] (m) */
  readonly posFromMomentRefM: readonly [number, number, number];
  /** 条带局部弦长 (m) */
  readonly chordM: number;
  /** 条带局部展长 (m) */
  readonly spanM: number;
  /** 局部法向/升力斜率 cla (1/rad) */
  readonly cla: number;
  /** 条带法向轴：'z' 为水平翼面/平尾（受 α 影响），'y' 为垂尾（受 β 影响） */
  readonly normalAxis: 'z' | 'y';
}

export interface PostStallFallbackConfig {
  readonly fidelity?: FidelityTag;
  readonly geometry: ReferenceGeometry;
  /** 90° 平板阻力系数 CD90（典型值 1.6 ~ 2.0） */
  readonly cd90: number;
  /** 平板最大法向力系数 CN_max（典型值 1.6 ~ 2.0） */
  readonly cnMax: number;
  /** 零迎角最小轴向阻力系数 CX0（典型值 0.02 ~ 0.04） */
  readonly cx0: number;
  /** 侧向最大法向力系数 CY_max */
  readonly cyMax?: number;
  /** 饱和无量纲旋转阻尼基准值（典型负值） */
  readonly clpSat?: number;
  readonly cmqSat?: number;
  readonly cnrSat?: number;
  /** 无量纲角速率软饱和上限（防止极大角速率下阻尼爆炸） */
  readonly omegaHatSat?: number;
  /** 低速分母保护下限 V_min (m/s) */
  readonly vMinMS: number;
  /** 可选几何条带（用于在全迎角/尾旋区提供机翼与尾翼自然阻尼与恢复力矩） */
  readonly strips?: readonly AeroStripSpec[];
}

function softSaturate(x: number, limit: number): number {
  if (limit <= 0) return x;
  return limit * Math.tanh(x / limit);
}

export class PostStallFallback implements AeroSubModel {
  public readonly fidelity: FidelityTag;
  private readonly cfg: PostStallFallbackConfig;

  constructor(config: PostStallFallbackConfig) {
    this.fidelity = config.fidelity ?? 'parametric_open';
    this.cfg = config;
  }

  public evaluateBodyCoeffs(input: AeroEvalInput, out: BodyAeroCoeffs): void {
    const geom = this.cfg.geometry;
    const S = geom.wingAreaM2;
    const b = geom.wingSpanM;
    const cbar = geom.meanChordM;

    const sa = Math.sin(input.alphaRad);
    const ca = Math.cos(input.alphaRad);
    const sb = Math.sin(input.betaRad);
    const cb = Math.cos(input.betaRad);

    // 1. 全向平板法向力与轴向力（FRD 体轴）
    // 正迎角 alpha > 0 -> 气动力沿 -Z（向上），故 CZ < 0
    const czPlate = -this.cfg.cnMax * sa * Math.abs(sa) * cb * cb;
    const cxPlate = -(this.cfg.cx0 * ca * Math.abs(ca) + 0.15 * this.cfg.cd90 * sa * sa * Math.sign(ca));
    const cyMax = this.cfg.cyMax ?? 0.85 * this.cfg.cnMax;
    const cyPlate = -cyMax * sb * Math.abs(sb);

    // 平板大迎角压心后移产生温和恢复低头力矩
    let cx = cxPlate;
    let cy = cyPlate;
    let cz = czPlate;
    let cl = -0.08 * sb * Math.abs(sa);
    let cm = 0.12 * czPlate; // CZ < 0 且压心在参考点后方 -> 产生低头力矩（Cm < 0）
    let cn = 0.15 * (-cyPlate);

    // 2. 低速保护与软饱和无量纲旋转阻尼
    const vEff = Math.max(input.airspeedMS, this.cfg.vMinMS);
    const inv2V = 0.5 / vEff;
    const sat = this.cfg.omegaHatSat ?? 0.6;
    const pHat = softSaturate(input.pRadS * b * inv2V, sat);
    const qHat = softSaturate(input.qRadS * cbar * inv2V, sat);
    const rHat = softSaturate(input.rRadS * b * inv2V, sat);

    cl += (this.cfg.clpSat ?? -0.25) * pHat;
    cm += (this.cfg.cmqSat ?? -4.0) * qHat;
    cn += (this.cfg.cnrSat ?? -0.35) * rHat;

    // 3. 可选条带积分（每个条带在局部风速下按全向平板+线性升力融合，并绕 momentRef 求力矩）
    const strips = this.cfg.strips;
    if (strips && strips.length > 0 && input.airspeedMS > 1e-6) {
      const u = input.airspeedMS * ca * cb;
      const v = input.airspeedMS * sb;
      const w = input.airspeedMS * sa * cb;
      const invV2 = 1 / (vEff * vEff);

      for (let i = 0; i < strips.length; i++) {
        const st = strips[i]!;
        const rx = st.posFromMomentRefM[0];
        const ry = st.posFromMomentRefM[1];
        const rz = st.posFromMomentRefM[2];

        // 局部速度 v_loc = v_body + omega × r
        const ux = u + (input.qRadS * rz - input.rRadS * ry);
        const vy = v + (input.rRadS * rx - input.pRadS * rz);
        const wz = w + (input.pRadS * ry - input.qRadS * rx);

        const areaRatio = (st.chordM * st.spanM) / S;
        if (st.normalAxis === 'z') {
          const vPlaneSq = ux * ux + wz * wz;
          const aLoc = Math.atan2(wz, ux);
          const cnLoc = Math.sin(2 * aLoc) * Math.min(1, st.cla / 4) * 0.5 + this.cfg.cnMax * Math.sin(aLoc) * Math.abs(Math.sin(aLoc)) * 0.5;
          const dCz = -cnLoc * areaRatio * (vPlaneSq * invV2) * 0.25;
          cz += dCz;
          // 力矩贡献：r × [0, 0, dCz] = [ry * dCz, -rx * dCz, 0]
          cl += (ry * dCz) / b;
          cm += (-rx * dCz) / cbar;
        } else {
          const vPlaneSq = ux * ux + vy * vy;
          const bLoc = Math.atan2(vy, ux);
          const dCy = -this.cfg.cnMax * Math.sin(bLoc) * Math.abs(Math.sin(bLoc)) * areaRatio * (vPlaneSq * invV2) * 0.25;
          cy += dCy;
          // 力矩贡献：r × [0, dCy, 0] = [-rz * dCy, 0, rx * dCy]
          cl += (-rz * dCy) / b;
          cn += (rx * dCy) / b;
        }
      }
    }

    out.cx = cx;
    out.cy = cy;
    out.cz = cz;
    out.cl = cl;
    out.cm = cm;
    out.cn = cn;
  }
}
