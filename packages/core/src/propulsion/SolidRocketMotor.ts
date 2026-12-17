/**
 * 固体火箭发动机模型（SolidRocketMotor）。
 *
 * 物理规范（严格对齐实施计划 4.1 节与 4.4 节）：
 * - 多段装药海平面推力曲线 T_SL(t) 与质量流量曲线 mdot_p(t)（支持助推-巡航多段构型）；
 * - 高空背压补偿：燃烧期间
 *     T(h) = max(0, T_SL(t) + (p_SL - p(h)) * A_e)
 *   熄火后（未点火、超过燃烧时间、T_SL <= 0 或装药耗尽）强制 T(h) === 0、mdot_p === 0，
 *   严禁因高空低压在熄火后产生幽灵背压推力；
 * - 装药燃耗质心与自身惯量变化表（随剩余装药分数插值）；
 * - 完整输出排气面坐标 r_e 与质量流出率 mdot_p 供 SixDofBody 施加 Thomson 射流阻尼力矩：
 *     M_jet_damp = -mdot_p * (r_e - r_cg) × (w_b × (r_e - r_cg))。
 */

import { ISA_P0 } from '../atmosphere/ISA1976.js';
import { clampValue } from '../dynamics/Actuator.js';
import { createHuntCursor, interp1D, type HuntCursor } from '../math/interp.js';
import { createVec3, vec3Cross, vec3Sub, vec3Zero } from '../math/vec3.js';
import {
  cleanZero,
  clearPropulsionOutput,
  computeNominalThrustDirection,
  type PropulsionFidelity,
  type PropulsionOutput,
  type ThrustLineAngles
} from './types.js';

export interface PropellantGeometrySchedule {
  /** 剩余装药质量分数网格（递增，范围 [0, 1]） */
  readonly fractionGrid: Float64Array;
  readonly cgXM: Float64Array;
  readonly cgYM: Float64Array;
  readonly cgZM: Float64Array;
  readonly ixxKgM2: Float64Array;
  readonly iyyKgM2: Float64Array;
  readonly izzKgM2: Float64Array;
}

export interface SolidRocketMotorConfig {
  readonly id: string;
  readonly fidelity: PropulsionFidelity;
  readonly provenance: string;
  /** 燃烧时间网格 t (s)，严格递增，起始为 0 */
  readonly timeGridSec: Float64Array;
  /** 对应海平面标称推力 T_SL(t) (N) */
  readonly seaLevelThrustN: Float64Array;
  /** 对应推进剂质量流量 mdot_p(t) (kg/s) */
  readonly massFlowRateKgS: Float64Array;
  /** 总燃烧时间上限 (s) */
  readonly burnTimeSec: number;
  /** 喷管出口面积 A_e (m^2) */
  readonly nozzleExitAreaM2: number;
  /** 喷管排气面坐标 r_e（结构基准 FRD，m），兼作推力与射流阻尼参考点 */
  readonly nozzleExitPointM: readonly [number, number, number];
  /** 推力线安装角（默认沿 FRD +X） */
  readonly thrustLineAngles?: ThrustLineAngles;
  /** 参考海平面大气压 p_SL (Pa)，默认 ISA_P0 = 101325 Pa */
  readonly referenceSeaLevelPressurePa?: number;
  /** 初始装药质量 (kg) */
  readonly initialPropellantMassKg: number;
  /** 可选：装药燃耗质心与自身惯量变化表 */
  readonly propellantSchedule?: PropellantGeometrySchedule;
}

export interface SolidRocketEvalInput {
  /** 是否已点火 */
  readonly ignited: boolean;
  /** 自点火时刻起的燃烧耗时 t_burn (s) */
  readonly burnElapsedSec: number;
  /** 当前剩余装药质量 (kg) */
  readonly remainingPropellantKg: number;
  /** 当前环境静压 p(h) (Pa) */
  readonly ambientPressurePa: number;
  /** 瞬时整机质心 r_cg（结构基准 FRD，m） */
  readonly cgM: Float64Array;
}

export interface SolidRocketEvalResult {
  /** 是否处于有效燃烧状态 */
  isBurning: boolean;
  /** 海平面标称推力 T_SL(t) (N) */
  seaLevelThrustN: number;
  /** 高空背压推力增量 (p_SL - p(h)) * A_e (N)，熄火时为 0 */
  backPressureDeltaN: number;
  /** 实际高空毛推力 T(h) (N) */
  thrustN: number;
  /** 推进剂质量流量 mdot_p (kg/s) */
  massFlowRateKgS: number;
  /** 机体系推力矢量（未含燃气舵损耗，FRD，N） */
  readonly thrustForceBodyN: Float64Array;
  /** 绕瞬时质心推力力矩 (r_e - r_cg) × F_thrust（FRD，N*m） */
  readonly thrustMomentCgNm: Float64Array;
  /** 排气面坐标 r_e（供射流阻尼使用，m） */
  readonly nozzleExitPointM: Float64Array;
}

export function createSolidRocketEvalResult(): SolidRocketEvalResult {
  return {
    isBurning: false,
    seaLevelThrustN: 0,
    backPressureDeltaN: 0,
    thrustN: 0,
    massFlowRateKgS: 0,
    thrustForceBodyN: createVec3(),
    thrustMomentCgNm: createVec3(),
    nozzleExitPointM: createVec3()
  };
}

export interface PropellantGeometrySample {
  readonly cgM: Float64Array;
  readonly inertiaDiagKgM2: Float64Array;
}

export function createPropellantGeometrySample(): PropellantGeometrySample {
  return {
    cgM: createVec3(),
    inertiaDiagKgM2: createVec3()
  };
}

/**
 * 纯函数：计算固体火箭 Thomson 射流阻尼力矩
 *   M_jet_damp = -mdot_p * (r_e - r_cg) × (w_b × (r_e - r_cg))
 * （与 SixDofBody.ts 内核公式完全同源，便于独立核算）。
 */
export function computeRocketJetDampingMoment(
  outMomentNm: Float64Array,
  massFlowRateKgS: number,
  nozzleExitPointM: Float64Array,
  cgM: Float64Array,
  omegaBodyRadS: Float64Array
): Float64Array {
  if (massFlowRateKgS <= 0) {
    vec3Zero(outMomentNm);
    return outMomentNm;
  }
  const dx = nozzleExitPointM[0]! - cgM[0]!;
  const dy = nozzleExitPointM[1]! - cgM[1]!;
  const dz = nozzleExitPointM[2]! - cgM[2]!;
  const px = omegaBodyRadS[0]!;
  const py = omegaBodyRadS[1]!;
  const pz = omegaBodyRadS[2]!;

  // c = w_b × d
  const cx = py * dz - pz * dy;
  const cy = pz * dx - px * dz;
  const cz = px * dy - py * dx;

  // d × c
  const mx = dy * cz - dz * cy;
  const my = dz * cx - dx * cz;
  const mz = dx * cy - dy * cx;

  outMomentNm[0] = cleanZero(-massFlowRateKgS * mx);
  outMomentNm[1] = cleanZero(-massFlowRateKgS * my);
  outMomentNm[2] = cleanZero(-massFlowRateKgS * mz);
  return outMomentNm;
}

export class SolidRocketMotor {
  public readonly id: string;
  public readonly fidelity: PropulsionFidelity;
  public readonly provenance: string;
  public readonly burnTimeSec: number;
  public readonly nozzleExitAreaM2: number;
  public readonly nozzleExitPointM: Float64Array;
  public readonly thrustDirectionBody: Float64Array;
  public readonly referenceSeaLevelPressurePa: number;
  public readonly initialPropellantMassKg: number;

  private readonly config: SolidRocketMotorConfig;
  private readonly timeCursor: HuntCursor = createHuntCursor(1);
  private readonly fracCursor: HuntCursor = createHuntCursor(1);
  private readonly armTmp = createVec3();

  constructor(config: SolidRocketMotorConfig) {
    const n = config.timeGridSec.length;
    if (n === 0 || config.seaLevelThrustN.length !== n || config.massFlowRateKgS.length !== n) {
      throw new Error(`Invalid SolidRocketMotor curve lengths in ${config.id}`);
    }
    if (config.burnTimeSec < 0 || config.nozzleExitAreaM2 < 0 || config.initialPropellantMassKg < 0) {
      throw new Error(`Invalid SolidRocketMotor physical parameters in ${config.id}`);
    }
    if (config.propellantSchedule) {
      const m = config.propellantSchedule.fractionGrid.length;
      const ps = config.propellantSchedule;
      if (
        m === 0 ||
        ps.cgXM.length !== m ||
        ps.cgYM.length !== m ||
        ps.cgZM.length !== m ||
        ps.ixxKgM2.length !== m ||
        ps.iyyKgM2.length !== m ||
        ps.izzKgM2.length !== m
      ) {
        throw new Error(`Invalid SolidRocketMotor propellantSchedule lengths in ${config.id}`);
      }
    }

    this.config = config;
    this.id = config.id;
    this.fidelity = config.fidelity;
    this.provenance = config.provenance;
    this.burnTimeSec = config.burnTimeSec;
    this.nozzleExitAreaM2 = config.nozzleExitAreaM2;
    this.nozzleExitPointM = createVec3(
      config.nozzleExitPointM[0],
      config.nozzleExitPointM[1],
      config.nozzleExitPointM[2]
    );
    this.thrustDirectionBody = createVec3();
    computeNominalThrustDirection(this.thrustDirectionBody, config.thrustLineAngles);
    this.referenceSeaLevelPressurePa = config.referenceSeaLevelPressurePa ?? ISA_P0;
    this.initialPropellantMassKg = config.initialPropellantMassKg;
  }

  /**
   * 查询当前剩余装药质量对应的瞬时装药质心与自身惯量（无表时返回排气点/零惯量）。
   */
  public evaluatePropellantGeometryInPlace(
    remainingPropellantKg: number,
    out: PropellantGeometrySample
  ): PropellantGeometrySample {
    const ps = this.config.propellantSchedule;
    if (!ps || this.initialPropellantMassKg <= 0) {
      vec3Zero(out.cgM);
      vec3Zero(out.inertiaDiagKgM2);
      return out;
    }
    const frac = clampValue(remainingPropellantKg / this.initialPropellantMassKg, 0, 1);
    out.cgM[0] = cleanZero(interp1D(ps.fractionGrid, ps.cgXM, frac, this.fracCursor, 0));
    out.cgM[1] = cleanZero(interp1D(ps.fractionGrid, ps.cgYM, frac, this.fracCursor, 0));
    out.cgM[2] = cleanZero(interp1D(ps.fractionGrid, ps.cgZM, frac, this.fracCursor, 0));
    out.inertiaDiagKgM2[0] = Math.max(
      0,
      interp1D(ps.fractionGrid, ps.ixxKgM2, frac, this.fracCursor, 0)
    );
    out.inertiaDiagKgM2[1] = Math.max(
      0,
      interp1D(ps.fractionGrid, ps.iyyKgM2, frac, this.fracCursor, 0)
    );
    out.inertiaDiagKgM2[2] = Math.max(
      0,
      interp1D(ps.fractionGrid, ps.izzKgM2, frac, this.fracCursor, 0)
    );
    return out;
  }

  /**
   * 原地计算固体火箭当前推力、背压增量、质量流量与力矩（零堆分配）。
   */
  public evaluateInPlace(input: SolidRocketEvalInput, out: SolidRocketEvalResult): SolidRocketEvalResult {
    out.nozzleExitPointM[0] = this.nozzleExitPointM[0]!;
    out.nozzleExitPointM[1] = this.nozzleExitPointM[1]!;
    out.nozzleExitPointM[2] = this.nozzleExitPointM[2]!;

    const withinTime =
      input.ignited &&
      input.burnElapsedSec >= 0 &&
      input.burnElapsedSec <= this.burnTimeSec &&
      input.remainingPropellantKg > 0;

    if (!withinTime) {
      out.isBurning = false;
      out.seaLevelThrustN = 0;
      out.backPressureDeltaN = 0;
      out.thrustN = 0;
      out.massFlowRateKgS = 0;
      vec3Zero(out.thrustForceBodyN);
      vec3Zero(out.thrustMomentCgNm);
      return out;
    }

    const tSL = interp1D(
      this.config.timeGridSec,
      this.config.seaLevelThrustN,
      input.burnElapsedSec,
      this.timeCursor,
      0
    );
    const mdot = interp1D(
      this.config.timeGridSec,
      this.config.massFlowRateKgS,
      input.burnElapsedSec,
      this.timeCursor,
      0
    );

    // 若多段曲线中间存在滑行停燃段（T_SL <= 0 且 mdot <= 0），严禁触发背压幽灵推力
    if (tSL <= 0 && mdot <= 0) {
      out.isBurning = false;
      out.seaLevelThrustN = 0;
      out.backPressureDeltaN = 0;
      out.thrustN = 0;
      out.massFlowRateKgS = 0;
      vec3Zero(out.thrustForceBodyN);
      vec3Zero(out.thrustMomentCgNm);
      return out;
    }

    const backPressureDelta = (this.referenceSeaLevelPressurePa - input.ambientPressurePa) * this.nozzleExitAreaM2;
    const thrustH = Math.max(0, tSL + backPressureDelta);
    const effMdot = Math.max(0, mdot);

    out.isBurning = thrustH > 0 || effMdot > 0;
    out.seaLevelThrustN = cleanZero(Math.max(0, tSL));
    out.backPressureDeltaN = cleanZero(backPressureDelta);
    out.thrustN = cleanZero(thrustH);
    out.massFlowRateKgS = cleanZero(effMdot);

    out.thrustForceBodyN[0] = cleanZero(this.thrustDirectionBody[0]! * thrustH);
    out.thrustForceBodyN[1] = cleanZero(this.thrustDirectionBody[1]! * thrustH);
    out.thrustForceBodyN[2] = cleanZero(this.thrustDirectionBody[2]! * thrustH);

    vec3Sub(this.armTmp, this.nozzleExitPointM, input.cgM);
    vec3Cross(out.thrustMomentCgNm, this.armTmp, out.thrustForceBodyN);
    out.thrustMomentCgNm[0] = cleanZero(out.thrustMomentCgNm[0]!);
    out.thrustMomentCgNm[1] = cleanZero(out.thrustMomentCgNm[1]!);
    out.thrustMomentCgNm[2] = cleanZero(out.thrustMomentCgNm[2]!);

    return out;
  }

  /**
   * 直接将纯固体火箭输出（不含燃气舵）写入标准 PropulsionOutput。
   */
  public writeToPropulsionOutput(
    evalRes: SolidRocketEvalResult,
    outProp: PropulsionOutput
  ): PropulsionOutput {
    clearPropulsionOutput(outProp);
    outProp.propForceBodyN[0] = evalRes.thrustForceBodyN[0]!;
    outProp.propForceBodyN[1] = evalRes.thrustForceBodyN[1]!;
    outProp.propForceBodyN[2] = evalRes.thrustForceBodyN[2]!;
    outProp.propMomentCgNm[0] = evalRes.thrustMomentCgNm[0]!;
    outProp.propMomentCgNm[1] = evalRes.thrustMomentCgNm[1]!;
    outProp.propMomentCgNm[2] = evalRes.thrustMomentCgNm[2]!;
    outProp.jetExitPointM[0] = evalRes.nozzleExitPointM[0]!;
    outProp.jetExitPointM[1] = evalRes.nozzleExitPointM[1]!;
    outProp.jetExitPointM[2] = evalRes.nozzleExitPointM[2]!;
    outProp.jetMassFlowRateKgS = evalRes.massFlowRateKgS;
    outProp.fuelFlowKgS = evalRes.massFlowRateKgS;
    outProp.grossThrustN = evalRes.thrustN;
    outProp.netThrustBodyXN = evalRes.thrustForceBodyN[0]!;
    return outProp;
  }
}
