/**
 * 多支柱油气缓冲起落架系统（全链路 SI + FRD + NED，热路径零堆分配）。
 *
 * 物理特性：
 * - 支柱几何运动学：结构基准上铰点 r_attach 沿单位轴 s_b 伸展长度 L_0；
 *   压缩行程 s 精确保持轮底接触点贴合地面 D = groundNedZM（当 s_geo <= s_max 时零穿地），
 *   打底时明确报告超行程与穿地深度 penetrationM > 0。
 * - 油气弹簧 + 压缩/回弹非对称液压阻尼（含二次节流阻尼与末段防撞块）。
 * - 集成松弛长度 + 低速刷毛静摩擦轮胎，支持前轮转向与左/右差动刹车。
 * - 200Hz 步边界接地判定（含单步预测触地余量，确保着陆首步即刻切入 N*200Hz 固定子步长）。
 */

import { clampValue } from '../dynamics/Actuator.js';
import {
  STATE_IDX_OMEGA,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VEL
} from '../dynamics/SixDofBody.js';
import type { MassSnapshot } from '../mass/MassProperties.js';
import {
  quatNormalize,
  quatRotateBodyToNed,
  quatRotateNedToBody
} from '../math/quat.js';
import {
  createVec3,
  vec3Add,
  vec3Cross,
  vec3AddScaled,
  vec3Set,
  vec3Sub
} from '../math/vec3.js';
import { cleanZero, normalizeAxis } from '../propulsion/types.js';
import {
  landingGearSystemConfigSchema,
  type GearStrutConfig,
  type LandingGearSystemConfig,
  type LandingGearSystemConfigInput
} from '../schema/stiffnessGates.js';
import {
  createTireEvalResult,
  evaluateRelaxationTire,
  projectTireContinuousState,
  type TireEvalResult
} from './RelaxationTire.js';
import {
  clearLandingGearOutput,
  createLandingGearOutput,
  TIRE_CONTINUOUS_STATE_DIM,
  type GearControlInput,
  type LandingGearOutput
} from './types.js';

const PRELOAD_RAMP_M = 0.002;
const DAMP_RATE_SMOOTH_MS = 0.001;
const MIN_VERTICAL_PROJ = 0.2;

function smoothStep01(u: number): number {
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  return u * u * (3 - 2 * u);
}

/**
 * 计算单条油气支柱的轴向弹簧力（单调递增，在 s=0 处 C^1 连续为 0）。
 */
export function evaluateOleoSpringForce(
  strokeM: number,
  geometricCompressionM: number,
  strut: GearStrutConfig
): number {
  if (strokeM <= 0) {
    return 0;
  }

  const s = strokeM;
  const sMax = strut.maxStrokeM;
  const preloadRamp = smoothStep01(s / PRELOAD_RAMP_M);
  let fSpring =
    strut.preloadN * preloadRamp +
    strut.springStiffnessNPerM * s +
    strut.springQuadraticNPerM2 * s * s;

  // 可选多方油气气室非线性递增项
  if (strut.gasCompressionRatio > 0 && strut.gasReferenceForceN > 0) {
    const ratio = clampValue(s / sMax, 0, 0.99);
    const denom = Math.max(1 - strut.gasCompressionRatio * ratio, 0.05);
    const gasFactor = Math.pow(1 / denom, strut.gasPolytropicIndex) - 1;
    fSpring += strut.gasReferenceForceN * gasFactor;
  }

  // 末段防撞块渐增保护（s > bumpStopStartRatio * sMax）
  const stopStart = strut.bumpStopStartRatio * sMax;
  if (s > stopStart) {
    const excess = s - stopStart;
    const stopZone = Math.max(sMax - stopStart, 0.02);
    const bumpK = strut.bumpStopStiffnessMultiplier * strut.springStiffnessNPerM;
    fSpring += bumpK * excess * (1 + excess / stopZone);
  }

  // 若发生几何打底超行程（s_geo > s_max），施加硬接触刚度并如实上报 penetrationM > 0
  if (geometricCompressionM > sMax) {
    const over = geometricCompressionM - sMax;
    const hardK = Math.max(strut.bumpStopStiffnessMultiplier, 12) * 5 * strut.springStiffnessNPerM;
    fSpring += hardK * over;
  }

  return fSpring;
}

/**
 * 计算单条油气支柱的压缩/回弹非对称液压阻尼力（含二次节流项，s_dot=0 处 C^1 光滑）。
 */
export function evaluateOleoDampingForce(strokeRateMs: number, strut: GearStrutConfig): number {
  if (strokeRateMs === 0) {
    return 0;
  }
  // 在 [-DAMP_RATE_SMOOTH_MS, +DAMP_RATE_SMOOTH_MS] 平滑切换压缩/回弹阻尼系数
  const wComp = smoothStep01((strokeRateMs + DAMP_RATE_SMOOTH_MS) / (2 * DAMP_RATE_SMOOTH_MS));
  const cLin =
    wComp * strut.compressionDampingNsPerM + (1 - wComp) * strut.reboundDampingNsPerM;
  const cQuad =
    wComp * strut.compressionQuadraticDampingNs2PerM2 +
    (1 - wComp) * strut.reboundQuadraticDampingNs2PerM2;

  return cLin * strokeRateMs + cQuad * strokeRateMs * Math.abs(strokeRateMs);
}

/**
 * 多支柱油气起落架系统（热路径零堆分配）。
 */
export class LandingGearSystem {
  public readonly config: LandingGearSystemConfig;
  public readonly strutCount: number;
  public readonly continuousStateDim: number;
  public readonly substepsOnContact: number;
  public readonly baseStepDtSec: number;
  public readonly substepDtSec: number;

  private readonly strutAxesBody: Float64Array[];
  private readonly attachPointsBody: Float64Array[];

  // 全部热路径临时缓冲区
  private readonly qNormTmp = new Float64Array(4);
  private readonly rAttachCgTmp = createVec3();
  private readonly rContactCgTmp = createVec3();
  private readonly pAttachNedTmp = createVec3();
  private readonly axisNedTmp = createVec3();
  private readonly pWheel0NedTmp = createVec3();
  private readonly omegaCrossRTmp = createVec3();
  private readonly vContactBodyTmp = createVec3();
  private readonly vContactNedTmp = createVec3();
  private readonly xAxisBodyTmp = new Float64Array([1, 0, 0]);
  private readonly yAxisBodyTmp = new Float64Array([0, 1, 0]);
  private readonly fwdNedTmp = createVec3();
  private readonly rightNedTmp = createVec3();
  private readonly forceNedTmp = createVec3();
  private readonly forceBodyTmp = createVec3();
  private readonly momentCgTmp = createVec3();
  private readonly tireResultTmp: TireEvalResult = createTireEvalResult();

  constructor(rawConfig: LandingGearSystemConfigInput) {
    // 构造时强制执行 Zod 完整校验（含 V_max * dt_sub / L < 2 刚性门禁）
    const parsed = landingGearSystemConfigSchema.parse(rawConfig);
    this.config = parsed;
    this.strutCount = parsed.struts.length;
    this.continuousStateDim = this.strutCount * TIRE_CONTINUOUS_STATE_DIM;
    this.substepsOnContact = parsed.substepsOnContact;
    this.baseStepDtSec = parsed.baseStepDtSec;
    this.substepDtSec = parsed.baseStepDtSec / parsed.substepsOnContact;

    this.strutAxesBody = parsed.struts.map((s) => {
      const v = createVec3();
      normalizeAxis(v, s.strutAxisBody[0], s.strutAxisBody[1], s.strutAxisBody[2]);
      return v;
    });
    this.attachPointsBody = parsed.struts.map((s) => {
      const v = createVec3();
      vec3Set(v, s.attachPointM[0], s.attachPointM[1], s.attachPointM[2]);
      return v;
    });
  }

  public createOutput(): LandingGearOutput {
    return createLandingGearOutput(this.config.struts.map((s) => s.id));
  }

  /**
   * 在 200Hz 主步边界判定是否处于接地或本步内即将触地（从而切换到 N*200Hz 固定子步长）。
   */
  public shouldUseContactSubsteps(
    state: Float64Array,
    mass: MassSnapshot,
    baseDtSec: number,
    deployed: boolean
  ): boolean {
    if (!deployed) {
      return false;
    }

    quatNormalize(this.qNormTmp, state, 0, STATE_IDX_QUAT);
    const groundD = this.config.groundNedZM;
    const margin = this.config.contactPredictMarginM;
    const posN = state[STATE_IDX_POS]!;
    const posE = state[STATE_IDX_POS + 1]!;
    const posD = state[STATE_IDX_POS + 2]!;

    for (let i = 0; i < this.strutCount; i++) {
      const strut = this.config.struts[i]!;
      const attachB = this.attachPointsBody[i]!;
      const axisB = this.strutAxesBody[i]!;

      // 上铰点相对质心坐标与未压缩轮底相对质心坐标
      vec3Sub(this.rAttachCgTmp, attachB, mass.cgM);
      vec3AddScaled(this.rContactCgTmp, this.rAttachCgTmp, axisB, strut.uncompressedLengthM);

      // 转至 NED 世界坐标
      quatRotateBodyToNed(this.pWheel0NedTmp, this.qNormTmp, this.rContactCgTmp);
      const wheel0D = posD + this.pWheel0NedTmp[2]!;

      // 已接地或位于安全裕度内
      if (wheel0D >= groundD - margin) {
        return true;
      }

      // 结合未压缩轮底当前竖直下沉速度预测本步内是否触地
      vec3Cross(this.omegaCrossRTmp, state, this.rContactCgTmp, 0, STATE_IDX_OMEGA, 0);
      this.vContactBodyTmp[0] = state[STATE_IDX_VEL]! + this.omegaCrossRTmp[0]!;
      this.vContactBodyTmp[1] = state[STATE_IDX_VEL + 1]! + this.omegaCrossRTmp[1]!;
      this.vContactBodyTmp[2] = state[STATE_IDX_VEL + 2]! + this.omegaCrossRTmp[2]!;
      quatRotateBodyToNed(this.vContactNedTmp, this.qNormTmp, this.vContactBodyTmp);

      const vDown = this.vContactNedTmp[2]!;
      if (vDown > 0 && wheel0D + vDown * baseDtSec >= groundD - margin) {
        return true;
      }
      // 保留 posN/posE 读取避免未使用警告（实际仅需 D 分量）
      void posN;
      void posE;
    }

    return false;
  }

  /**
   * 评估全部支柱油气载荷与松弛/刷毛轮胎力，原地写入 outGear，并原地写入 4*nGear 个连续轮胎状态导数。
   */
  public evaluateInPlace(
    state: Float64Array,
    mass: MassSnapshot,
    tireStateOffset: number,
    control: GearControlInput,
    outGear: LandingGearOutput,
    outDeriv: Float64Array | null,
    tireDerivOffset: number
  ): void {
    clearLandingGearOutput(outGear);

    // 若起落架已收起，清空力并让连续轮胎态平滑衰减归零
    if (!control.deployed) {
      if (outDeriv !== null) {
        for (let i = 0; i < this.strutCount; i++) {
          const strut = this.config.struts[i]!;
          const sOff = tireStateOffset + i * TIRE_CONTINUOUS_STATE_DIM;
          const dOff = tireDerivOffset + i * TIRE_CONTINUOUS_STATE_DIM;
          evaluateRelaxationTire(
            0,
            0,
            0,
            0,
            strut.tire,
            state,
            sOff,
            outDeriv,
            dOff,
            this.tireResultTmp
          );
        }
      }
      return;
    }

    quatNormalize(this.qNormTmp, state, 0, STATE_IDX_QUAT);

    // 机身水平前向与右向基矢量（用于轮系水平面投影）
    quatRotateBodyToNed(this.fwdNedTmp, this.qNormTmp, this.xAxisBodyTmp);
    let fN = this.fwdNedTmp[0]!;
    let fE = this.fwdNedTmp[1]!;
    let fNorm = Math.hypot(fN, fE);
    if (fNorm > 1e-6) {
      fN /= fNorm;
      fE /= fNorm;
    } else {
      // 极罕见垂直姿态回退：由机身右轴推断水平方向
      quatRotateBodyToNed(this.rightNedTmp, this.qNormTmp, this.yAxisBodyTmp);
      const rN = this.rightNedTmp[0]!;
      const rE = this.rightNedTmp[1]!;
      const rNorm = Math.hypot(rN, rE);
      if (rNorm > 1e-6) {
        fN = rE / rNorm;
        fE = -rN / rNorm;
      } else {
        fN = 1;
        fE = 0;
      }
    }
    const rN = -fE;
    const rE = fN;

    const posN = state[STATE_IDX_POS]!;
    const posE = state[STATE_IDX_POS + 1]!;
    const posD = state[STATE_IDX_POS + 2]!;
    const groundD = this.config.groundNedZM;

    const steerCmd = clampValue(control.noseSteerCmd, -1, 1);
    const leftBrake = clampValue(control.leftBrakeCmd, 0, 1);
    const rightBrake = clampValue(control.rightBrakeCmd, 0, 1);

    for (let i = 0; i < this.strutCount; i++) {
      const strut = this.config.struts[i]!;
      const snap = outGear.struts[i]!;
      const attachB = this.attachPointsBody[i]!;
      const axisB = this.strutAxesBody[i]!;
      const sOff = tireStateOffset + i * TIRE_CONTINUOUS_STATE_DIM;
      const dOff = tireDerivOffset + i * TIRE_CONTINUOUS_STATE_DIM;

      // 1. 计算上铰点与未压缩轮底在 NED 下的位置
      vec3Sub(this.rAttachCgTmp, attachB, mass.cgM);
      quatRotateBodyToNed(this.pAttachNedTmp, this.qNormTmp, this.rAttachCgTmp);
      this.pAttachNedTmp[0] = posN + this.pAttachNedTmp[0]!;
      this.pAttachNedTmp[1] = posE + this.pAttachNedTmp[1]!;
      this.pAttachNedTmp[2] = posD + this.pAttachNedTmp[2]!;

      quatRotateBodyToNed(this.axisNedTmp, this.qNormTmp, axisB);
      const dzRaw = this.axisNedTmp[2]!;
      const dz = Math.max(dzRaw, MIN_VERTICAL_PROJ);

      vec3AddScaled(
        this.pWheel0NedTmp,
        this.pAttachNedTmp,
        this.axisNedTmp,
        strut.uncompressedLengthM
      );

      const wheel0D = this.pWheel0NedTmp[2]!;
      const penetrationRawD = wheel0D - groundD;

      if (penetrationRawD <= 0 || dzRaw <= 0) {
        // 未触地
        evaluateRelaxationTire(
          0,
          0,
          0,
          0,
          strut.tire,
          state,
          sOff,
          outDeriv,
          dOff,
          this.tireResultTmp
        );
        continue;
      }

      // 2. 支柱压缩行程、接地点与穿地检测
      const sGeo = penetrationRawD / dz;
      const strokeM = sGeo < strut.maxStrokeM ? sGeo : strut.maxStrokeM;
      const penetrationM = sGeo > strut.maxStrokeM ? (sGeo - strut.maxStrokeM) * dz : 0;

      // 实际接触点相对质心向量（机体系）：r_contact_cg = r_attach_cg + (L_0 - s) * axis_b
      const currentLengthM = strut.uncompressedLengthM - strokeM;
      vec3AddScaled(this.rContactCgTmp, this.rAttachCgTmp, axisB, currentLengthM);

      // 实际接触点 NED 坐标（sGeo <= sMax 时 D 坐标严格等于 groundD，零穿地）
      vec3AddScaled(snap.contactPointNedM, this.pAttachNedTmp, this.axisNedTmp, currentLengthM);

      // 3. 接地点运动学速度（含转动耦合 w_b × r_contact_cg）
      vec3Cross(this.omegaCrossRTmp, state, this.rContactCgTmp, 0, STATE_IDX_OMEGA, 0);
      this.vContactBodyTmp[0] = state[STATE_IDX_VEL]! + this.omegaCrossRTmp[0]!;
      this.vContactBodyTmp[1] = state[STATE_IDX_VEL + 1]! + this.omegaCrossRTmp[1]!;
      this.vContactBodyTmp[2] = state[STATE_IDX_VEL + 2]! + this.omegaCrossRTmp[2]!;
      quatRotateBodyToNed(this.vContactNedTmp, this.qNormTmp, this.vContactBodyTmp);

      const vContactN = this.vContactNedTmp[0]!;
      const vContactE = this.vContactNedTmp[1]!;
      const vContactD = this.vContactNedTmp[2]!;

      // 精确运动学压缩速率 s_dot = v_contact_D / d_z
      const strokeRateMs = vContactD / dz;

      // 4. 油气弹簧 + 非对称液压阻尼 => 单边地面法向支持力 F_N >= 0
      const fSpring = evaluateOleoSpringForce(strokeM, sGeo, strut);
      const fDamp = evaluateOleoDampingForce(strokeRateMs, strut);
      const fStrutTotal = fSpring + fDamp;
      const normalForceN = fStrutTotal > 0 ? fStrutTotal / dz : 0;

      // 5. 前轮转向与刹车分配
      const steerRad = strut.steerable ? steerCmd * strut.maxSteerAngleRad : 0;
      let brakeApplied = 0;
      if (strut.brakeGroup === 'left') {
        brakeApplied = leftBrake;
      } else if (strut.brakeGroup === 'right') {
        brakeApplied = rightBrake;
      } else if (strut.brakeGroup === 'both') {
        brakeApplied = 0.5 * (leftBrake + rightBrake);
      }

      const cosS = Math.cos(steerRad);
      const sinS = Math.sin(steerRad);
      const wLongN = cosS * fN + sinS * rN;
      const wLongE = cosS * fE + sinS * rE;
      const wLatN = -sinS * fN + cosS * rN;
      const wLatE = -sinS * fE + cosS * rE;

      const wheelVx = vContactN * wLongN + vContactE * wLongE;
      const wheelVy = vContactN * wLatN + vContactE * wLatE;

      // 6. 松弛长度 + 低速刷毛静摩擦轮胎受力与连续态导数
      evaluateRelaxationTire(
        normalForceN,
        wheelVx,
        wheelVy,
        brakeApplied,
        strut.tire,
        state,
        sOff,
        outDeriv,
        dOff,
        this.tireResultTmp
      );

      const fxWheel = this.tireResultTmp.longForceN;
      const fyWheel = this.tireResultTmp.latForceN;

      // 7. 地面反力由 NED 旋回 FRD 机体系，并计算绕瞬时质心力矩
      this.forceNedTmp[0] = fxWheel * wLongN + fyWheel * wLatN;
      this.forceNedTmp[1] = fxWheel * wLongE + fyWheel * wLatE;
      this.forceNedTmp[2] = -normalForceN;

      quatRotateNedToBody(this.forceBodyTmp, this.qNormTmp, this.forceNedTmp);
      vec3Cross(this.momentCgTmp, this.rContactCgTmp, this.forceBodyTmp);

      // 累加到总起落架载荷
      vec3Add(outGear.forceBodyN, outGear.forceBodyN, this.forceBodyTmp);
      vec3Add(outGear.momentCgNm, outGear.momentCgNm, this.momentCgTmp);

      // 更新单支柱与汇总遥测
      snap.inContact = true;
      snap.strokeM = strokeM;
      snap.geometricCompressionM = sGeo;
      snap.penetrationM = penetrationM;
      snap.strokeRateMs = strokeRateMs;
      snap.normalForceN = cleanZero(normalForceN);
      snap.tireLongForceN = fxWheel;
      snap.tireLatForceN = fyWheel;
      snap.wheelVelLongMs = cleanZero(wheelVx);
      snap.wheelVelLatMs = cleanZero(wheelVy);
      snap.steerAngleRad = cleanZero(steerRad);
      snap.brakeApplied = cleanZero(brakeApplied);
      snap.forceBodyN[0] = cleanZero(this.forceBodyTmp[0]!);
      snap.forceBodyN[1] = cleanZero(this.forceBodyTmp[1]!);
      snap.forceBodyN[2] = cleanZero(this.forceBodyTmp[2]!);

      outGear.contactCount += 1;
      outGear.totalNormalForceN += normalForceN;
      const strokeRatio = strokeM / strut.maxStrokeM;
      if (strokeRatio > outGear.maxStrokeRatio) {
        outGear.maxStrokeRatio = strokeRatio;
      }
      if (penetrationM > outGear.maxPenetrationM) {
        outGear.maxPenetrationM = penetrationM;
      }
    }

    outGear.forceBodyN[0] = cleanZero(outGear.forceBodyN[0]!);
    outGear.forceBodyN[1] = cleanZero(outGear.forceBodyN[1]!);
    outGear.forceBodyN[2] = cleanZero(outGear.forceBodyN[2]!);
    outGear.momentCgNm[0] = cleanZero(outGear.momentCgNm[0]!);
    outGear.momentCgNm[1] = cleanZero(outGear.momentCgNm[1]!);
    outGear.momentCgNm[2] = cleanZero(outGear.momentCgNm[2]!);
  }

  /**
   * 完整积分步末对全部轮胎连续态执行保护性投影。
   */
  public postStepProject(state: Float64Array, tireStateOffset: number): void {
    for (let i = 0; i < this.strutCount; i++) {
      const strut = this.config.struts[i]!;
      projectTireContinuousState(strut.tire, state, tireStateOffset + i * TIRE_CONTINUOUS_STATE_DIM);
    }
  }
}
