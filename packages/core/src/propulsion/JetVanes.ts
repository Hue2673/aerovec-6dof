/**
 * 火箭喷流燃气舵模型（JetVanes）。
 *
 * 物理规范（严格对齐实施计划 4.4 节与阶段 2b 验收要求）：
 * - 零偏浸没于燃气流中带来 2%~5% 固有推力损失（intrinsicLossFraction）；
 * - 偏转产生升力型侧力：
 *     F_vane = k * T * sin(delta_eff)
 *   约 20° 发生气动失速（|delta| <= stallAngleRad 时精确 sin(delta)，超过失速角后平滑衰减），
 *   同时偏转引入诱导轴向推力损失 k_ind * T * sin^2(delta)；
 * - 支持多片燃气舵布局（如 4 片十字或 X 布局），各自按 (r_vane - r_cg) × F_vane 合成三轴力矩
 *   （支持俯仰、偏航与差动滚转控制）；
 * - **熄火严格清零铁律**：当 T <= 0 时，无论燃气舵偏转角多大，侧力、轴向推力与力矩严格为 +0；
 * - 每片燃气舵作动器严格遵守 tau >= 4 * dt 连续 / 解析指数离散门禁。
 */

import {
  clampValue,
  evaluateContinuousActuatorDerivative,
  isActuatorContinuousSafe,
  projectActuatorPosition,
  stepExactDiscreteActuator,
  type ActuatorSpec
} from '../dynamics/Actuator.js';
import { createVec3, vec3Cross, vec3Sub, vec3Zero } from '../math/vec3.js';
import type { SolidRocketEvalResult } from './SolidRocketMotor.js';
import {
  cleanZero,
  clearPropulsionOutput,
  computeNominalThrustDirection,
  normalizeAxis,
  type PropulsionOutput,
  type ThrustLineAngles
} from './types.js';

export interface JetVaneElementConfig {
  readonly name?: string;
  /** 燃气舵气动压心位置（结构基准 FRD，m） */
  readonly positionM: readonly [number, number, number];
  /** 正偏转 delta > 0 时产生侧力的单位方向（FRD，通常垂直于推力轴） */
  readonly forceAxis: readonly [number, number, number];
  /** 升力型侧力系数 k（F_vane = k * T * sin(delta_eff)） */
  readonly liftGainK: number;
  /** 偏转诱导阻力系数 k_ind（默认 0.5 * k） */
  readonly inducedDragGain?: number;
  /** 燃气舵失速角 (rad)，默认 20° (~0.349066 rad) */
  readonly stallAngleRad?: number;
  /** 失速后平滑衰减的最小升力保留比（默认 0.65，范围 (0, 1]） */
  readonly postStallFloorRatio?: number;
  /** 燃气舵作动器规格 */
  readonly actuator: ActuatorSpec;
}

export interface JetVanesConfig {
  readonly id: string;
  /** 零偏固有推力损失比例（推荐 0.02 ~ 0.05） */
  readonly intrinsicLossFraction: number;
  /** 喷管推力作用点坐标（结构基准 FRD，m） */
  readonly nozzlePointM: readonly [number, number, number];
  /** 推力线安装角（默认沿 FRD +X） */
  readonly thrustLineAngles?: ThrustLineAngles;
  /** 燃气舵叶片列表 */
  readonly vanes: readonly JetVaneElementConfig[];
}

export interface JetVanesEvaluation {
  /** 扣减固有损失与诱导阻力后的轴向推力 (N) */
  axialThrustN: number;
  /** 全部燃气舵产生的纯侧力合力 F_vane (FRD, N) */
  readonly vaneSideForceBodyN: Float64Array;
  /** 全部燃气舵侧力绕瞬时质心的纯力矩 M_vane (FRD, N*m) */
  readonly vaneMomentCgNm: Float64Array;
  /** 总合力 F_total = F_axial + F_vane (FRD, N) */
  readonly totalForceBodyN: Float64Array;
  /** 总合力矩 M_total = M_axial + M_vane (FRD, N*m) */
  readonly totalMomentCgNm: Float64Array;
  /** 各片燃气舵独立侧力幅值 (N) */
  readonly perVaneForceN: Float64Array;
  /** 是否任一燃气舵处于超过失速角状态 */
  anyStalled: boolean;
}

export function createJetVanesEvaluation(vaneCount: number): JetVanesEvaluation {
  return {
    axialThrustN: 0,
    vaneSideForceBodyN: createVec3(),
    vaneMomentCgNm: createVec3(),
    totalForceBodyN: createVec3(),
    totalMomentCgNm: createVec3(),
    perVaneForceN: new Float64Array(vaneCount),
    anyStalled: false
  };
}

const DEFAULT_STALL_ANGLE_RAD = (20 * Math.PI) / 180;

interface CompiledVane {
  readonly name: string;
  readonly positionM: Float64Array;
  readonly forceAxis: Float64Array;
  readonly liftGainK: number;
  readonly inducedDragGain: number;
  readonly stallAngleRad: number;
  readonly postStallFloorRatio: number;
  readonly actuator: ActuatorSpec;
}

/**
 * 计算单片燃气舵带 ~20° 失速特性的有效正弦升力因子 sin(delta_eff)。
 * - |delta| <= stallAngleRad：严格等于 sin(delta)；
 * - |delta| > stallAngleRad：在失速点 C^1 连续，平缓回落至 postStallFloorRatio * sin(stallAngleRad)。
 */
export function evaluateVaneEffectiveSin(
  deltaRad: number,
  stallAngleRad: number,
  postStallFloorRatio: number
): { effectiveSin: number; stalled: boolean } {
  const absD = Math.abs(deltaRad);
  if (absD === 0) {
    return { effectiveSin: 0, stalled: false };
  }
  if (absD <= stallAngleRad) {
    return { effectiveSin: Math.sin(deltaRad), stalled: false };
  }
  const sign = deltaRad >= 0 ? 1 : -1;
  const peakSin = Math.sin(stallAngleRad);
  const excess = absD - stallAngleRad;
  // 高斯衰减保证在 excess = 0 处导数为 0（光滑衔接峰值），随后平滑跌落至 floor 比例
  const decayWidth = Math.max(0.15, stallAngleRad * 0.6);
  const ratio = excess / decayWidth;
  const envelope = postStallFloorRatio + (1 - postStallFloorRatio) * Math.exp(-ratio * ratio);
  return {
    effectiveSin: sign * peakSin * envelope,
    stalled: true
  };
}

export class JetVanes {
  public readonly id: string;
  public readonly intrinsicLossFraction: number;
  public readonly nozzlePointM: Float64Array;
  public readonly thrustDirectionBody: Float64Array;
  public readonly vaneCount: number;

  private readonly vanes: readonly CompiledVane[];
  // 热路径预分配缓冲
  private readonly armTmp = createVec3();
  private readonly singleForceTmp = createVec3();
  private readonly singleMomentTmp = createVec3();
  private readonly axialForceTmp = createVec3();
  private readonly axialMomentTmp = createVec3();

  constructor(config: JetVanesConfig) {
    if (config.intrinsicLossFraction < 0 || config.intrinsicLossFraction >= 0.5) {
      throw new Error(
        `Invalid JetVanes intrinsicLossFraction (${config.intrinsicLossFraction}): expected [0, 0.5)`
      );
    }
    this.id = config.id;
    this.intrinsicLossFraction = config.intrinsicLossFraction;
    this.nozzlePointM = createVec3(
      config.nozzlePointM[0],
      config.nozzlePointM[1],
      config.nozzlePointM[2]
    );
    this.thrustDirectionBody = createVec3();
    computeNominalThrustDirection(this.thrustDirectionBody, config.thrustLineAngles);

    const compiled: CompiledVane[] = [];
    for (let i = 0; i < config.vanes.length; i++) {
      const v = config.vanes[i]!;
      if (v.liftGainK < 0) {
        throw new Error(`Invalid JetVane liftGainK (${v.liftGainK}) at index ${i}`);
      }
      const stallRad = v.stallAngleRad ?? DEFAULT_STALL_ANGLE_RAD;
      if (stallRad <= 0 || stallRad >= Math.PI / 2) {
        throw new Error(`Invalid JetVane stallAngleRad (${stallRad}) at index ${i}`);
      }
      const floorRatio = clampValue(v.postStallFloorRatio ?? 0.65, 0.05, 1.0);
      const forceAxis = createVec3();
      normalizeAxis(forceAxis, v.forceAxis[0], v.forceAxis[1], v.forceAxis[2]);
      compiled.push({
        name: v.name ?? `vane_${i}`,
        positionM: createVec3(v.positionM[0], v.positionM[1], v.positionM[2]),
        forceAxis,
        liftGainK: v.liftGainK,
        inducedDragGain: v.inducedDragGain ?? 0.5 * v.liftGainK,
        stallAngleRad: stallRad,
        postStallFloorRatio: floorRatio,
        actuator: v.actuator
      });
    }
    this.vanes = compiled;
    this.vaneCount = compiled.length;
  }

  public getVaneActuatorSpec(index: number): ActuatorSpec {
    return this.vanes[index]!.actuator;
  }

  public isVaneContinuousSafe(index: number, dtSec: number): boolean {
    return isActuatorContinuousSafe(this.vanes[index]!.actuator.tauSec, dtSec);
  }

  /** 计算连续燃气舵作动器导数（快作动器 tau < 4*dt 写入 0 由步边界离散更新） */
  public computeContinuousActuatorDerivatives(
    currentAngles: Float64Array,
    commandAngles: Float64Array,
    dtSec: number,
    outDerivatives: Float64Array,
    currentOffset = 0,
    commandOffset = 0,
    outOffset = 0
  ): void {
    for (let i = 0; i < this.vaneCount; i++) {
      const spec = this.vanes[i]!.actuator;
      if (isActuatorContinuousSafe(spec.tauSec, dtSec)) {
        outDerivatives[outOffset + i] = evaluateContinuousActuatorDerivative(
          currentAngles[currentOffset + i]!,
          commandAngles[commandOffset + i]!,
          spec
        );
      } else {
        outDerivatives[outOffset + i] = 0;
      }
    }
  }

  /** 完整步末投影/解析指数离散更新 */
  public finalizeStepActuators(
    anglesInOut: Float64Array,
    commandAngles: Float64Array,
    dtSec: number,
    anglesOffset = 0,
    commandOffset = 0
  ): void {
    for (let i = 0; i < this.vaneCount; i++) {
      const spec = this.vanes[i]!.actuator;
      const cur = anglesInOut[anglesOffset + i]!;
      const cmd = commandAngles[commandOffset + i]!;
      if (isActuatorContinuousSafe(spec.tauSec, dtSec)) {
        anglesInOut[anglesOffset + i] = projectActuatorPosition(cur, spec);
      } else {
        anglesInOut[anglesOffset + i] = stepExactDiscreteActuator(cur, cmd, dtSec, spec);
      }
    }
  }

  /**
   * 原地计算火箭推力经燃气舵后的轴向推力、纯侧力、力矩与总载荷（零堆分配）。
   * 铁律：当 grossThrustN <= 0（熄火）时，所有力与力矩严格归零为 +0。
   */
  public evaluateInPlace(
    grossThrustN: number,
    vaneAnglesRad: Float64Array,
    cgM: Float64Array,
    out: JetVanesEvaluation,
    anglesOffset = 0
  ): JetVanesEvaluation {
    out.axialThrustN = 0;
    vec3Zero(out.vaneSideForceBodyN);
    vec3Zero(out.vaneMomentCgNm);
    vec3Zero(out.totalForceBodyN);
    vec3Zero(out.totalMomentCgNm);
    out.perVaneForceN.fill(0);
    out.anyStalled = false;

    // 熄火硬性门禁：T <= 0 时燃气舵侧力严格为 0
    if (grossThrustN <= 0) {
      return out;
    }

    let inducedLossSum = 0;

    for (let i = 0; i < this.vaneCount; i++) {
      const v = this.vanes[i]!;
      const delta = clampValue(
        vaneAnglesRad[anglesOffset + i]!,
        v.actuator.minPos,
        v.actuator.maxPos
      );
      const absD = Math.abs(delta);
      let effectiveSin: number;
      if (absD === 0) {
        effectiveSin = 0;
      } else if (absD <= v.stallAngleRad) {
        effectiveSin = Math.sin(delta);
      } else {
        out.anyStalled = true;
        const sign = delta >= 0 ? 1 : -1;
        const peakSin = Math.sin(v.stallAngleRad);
        const excess = absD - v.stallAngleRad;
        const decayWidth = Math.max(0.15, v.stallAngleRad * 0.6);
        const ratio = excess / decayWidth;
        const envelope =
          v.postStallFloorRatio + (1 - v.postStallFloorRatio) * Math.exp(-ratio * ratio);
        effectiveSin = sign * peakSin * envelope;
      }

      const fMag = cleanZero(v.liftGainK * grossThrustN * effectiveSin);
      out.perVaneForceN[i] = fMag;

      const sinD = Math.sin(delta);
      inducedLossSum += v.inducedDragGain * sinD * sinD;

      this.singleForceTmp[0] = v.forceAxis[0]! * fMag;
      this.singleForceTmp[1] = v.forceAxis[1]! * fMag;
      this.singleForceTmp[2] = v.forceAxis[2]! * fMag;

      out.vaneSideForceBodyN[0] = out.vaneSideForceBodyN[0]! + this.singleForceTmp[0]!;
      out.vaneSideForceBodyN[1] = out.vaneSideForceBodyN[1]! + this.singleForceTmp[1]!;
      out.vaneSideForceBodyN[2] = out.vaneSideForceBodyN[2]! + this.singleForceTmp[2]!;

      vec3Sub(this.armTmp, v.positionM, cgM);
      vec3Cross(this.singleMomentTmp, this.armTmp, this.singleForceTmp);
      out.vaneMomentCgNm[0] = out.vaneMomentCgNm[0]! + this.singleMomentTmp[0]!;
      out.vaneMomentCgNm[1] = out.vaneMomentCgNm[1]! + this.singleMomentTmp[1]!;
      out.vaneMomentCgNm[2] = out.vaneMomentCgNm[2]! + this.singleMomentTmp[2]!;
    }

    out.vaneSideForceBodyN[0] = cleanZero(out.vaneSideForceBodyN[0]!);
    out.vaneSideForceBodyN[1] = cleanZero(out.vaneSideForceBodyN[1]!);
    out.vaneSideForceBodyN[2] = cleanZero(out.vaneSideForceBodyN[2]!);
    out.vaneMomentCgNm[0] = cleanZero(out.vaneMomentCgNm[0]!);
    out.vaneMomentCgNm[1] = cleanZero(out.vaneMomentCgNm[1]!);
    out.vaneMomentCgNm[2] = cleanZero(out.vaneMomentCgNm[2]!);

    const netAxialFactor = Math.max(0, 1 - this.intrinsicLossFraction - inducedLossSum);
    const axialThrust = cleanZero(grossThrustN * netAxialFactor);
    out.axialThrustN = axialThrust;

    this.axialForceTmp[0] = this.thrustDirectionBody[0]! * axialThrust;
    this.axialForceTmp[1] = this.thrustDirectionBody[1]! * axialThrust;
    this.axialForceTmp[2] = this.thrustDirectionBody[2]! * axialThrust;

    vec3Sub(this.armTmp, this.nozzlePointM, cgM);
    vec3Cross(this.axialMomentTmp, this.armTmp, this.axialForceTmp);

    out.totalForceBodyN[0] = cleanZero(this.axialForceTmp[0]! + out.vaneSideForceBodyN[0]!);
    out.totalForceBodyN[1] = cleanZero(this.axialForceTmp[1]! + out.vaneSideForceBodyN[1]!);
    out.totalForceBodyN[2] = cleanZero(this.axialForceTmp[2]! + out.vaneSideForceBodyN[2]!);

    out.totalMomentCgNm[0] = cleanZero(this.axialMomentTmp[0]! + out.vaneMomentCgNm[0]!);
    out.totalMomentCgNm[1] = cleanZero(this.axialMomentTmp[1]! + out.vaneMomentCgNm[1]!);
    out.totalMomentCgNm[2] = cleanZero(this.axialMomentTmp[2]! + out.vaneMomentCgNm[2]!);

    return out;
  }

  /**
   * 组合固体火箭评估结果与燃气舵，将推进力、力矩与射流阻尼参数写入 PropulsionOutput。
   */
  public writeCombinedRocketOutput(
    rocketEval: SolidRocketEvalResult,
    vaneAnglesRad: Float64Array,
    cgM: Float64Array,
    vaneEvalScratch: JetVanesEvaluation,
    outProp: PropulsionOutput,
    anglesOffset = 0
  ): PropulsionOutput {
    clearPropulsionOutput(outProp);
    this.evaluateInPlace(rocketEval.thrustN, vaneAnglesRad, cgM, vaneEvalScratch, anglesOffset);

    outProp.propForceBodyN[0] = vaneEvalScratch.totalForceBodyN[0]!;
    outProp.propForceBodyN[1] = vaneEvalScratch.totalForceBodyN[1]!;
    outProp.propForceBodyN[2] = vaneEvalScratch.totalForceBodyN[2]!;
    outProp.propMomentCgNm[0] = vaneEvalScratch.totalMomentCgNm[0]!;
    outProp.propMomentCgNm[1] = vaneEvalScratch.totalMomentCgNm[1]!;
    outProp.propMomentCgNm[2] = vaneEvalScratch.totalMomentCgNm[2]!;

    outProp.jetExitPointM[0] = rocketEval.nozzleExitPointM[0]!;
    outProp.jetExitPointM[1] = rocketEval.nozzleExitPointM[1]!;
    outProp.jetExitPointM[2] = rocketEval.nozzleExitPointM[2]!;
    outProp.jetMassFlowRateKgS = rocketEval.massFlowRateKgS;
    outProp.fuelFlowKgS = rocketEval.massFlowRateKgS;
    outProp.grossThrustN = rocketEval.thrustN;
    outProp.netThrustBodyXN = vaneEvalScratch.totalForceBodyN[0]!;
    return outProp;
  }
}

/**
 * 便捷工厂：构造 4 片十字布局燃气舵（上/下控偏航+滚转，左/右控俯仰+滚转）。
 *
 * 索引约定：
 * - 0: 右舵 (0, +R, 0)，正偏转产生 -Z 向上侧力（与升降舵同向：尾部向上力 -> 负俯仰低头，右舵向上 -> 左滚）
 * - 1: 左舵 (0, -R, 0)，正偏转产生 -Z 向上侧力（右+左同偏为纯俯仰；差动为纯滚转）
 * - 2: 下舵 (0, 0, +R)，正偏转产生 +Y 向右侧力（与方向舵同向：尾部向右力 -> 负偏航左偏）
 * - 3: 上舵 (0, 0, -R)，正偏转产生 +Y 向右侧力（下+上同偏为纯偏航；差动为纯滚转）
 */
export function createCruciformJetVanesConfig(params: {
  readonly id?: string;
  readonly nozzleXM: number;
  readonly vaneXM: number;
  readonly radialArmM: number;
  readonly intrinsicLossFraction: number;
  readonly perVaneLiftGainK: number;
  readonly inducedDragGain?: number;
  readonly stallAngleRad?: number;
  readonly actuator: ActuatorSpec;
}): JetVanesConfig {
  const r = params.radialArmM;
  const x = params.vaneXM;
  return {
    id: params.id ?? 'cruciform_jet_vanes',
    intrinsicLossFraction: params.intrinsicLossFraction,
    nozzlePointM: [params.nozzleXM, 0, 0],
    vanes: [
      {
        name: 'right_pitch',
        positionM: [x, r, 0],
        forceAxis: [0, 0, -1],
        liftGainK: params.perVaneLiftGainK,
        inducedDragGain: params.inducedDragGain,
        stallAngleRad: params.stallAngleRad,
        actuator: params.actuator
      },
      {
        name: 'left_pitch',
        positionM: [x, -r, 0],
        forceAxis: [0, 0, -1],
        liftGainK: params.perVaneLiftGainK,
        inducedDragGain: params.inducedDragGain,
        stallAngleRad: params.stallAngleRad,
        actuator: params.actuator
      },
      {
        name: 'bottom_yaw',
        positionM: [x, 0, r],
        forceAxis: [0, 1, 0],
        liftGainK: params.perVaneLiftGainK,
        inducedDragGain: params.inducedDragGain,
        stallAngleRad: params.stallAngleRad,
        actuator: params.actuator
      },
      {
        name: 'top_yaw',
        positionM: [x, 0, -r],
        forceAxis: [0, 1, 0],
        liftGainK: params.perVaneLiftGainK,
        inducedDragGain: params.inducedDragGain,
        stallAngleRad: params.stallAngleRad,
        actuator: params.actuator
      }
    ]
  };
}
