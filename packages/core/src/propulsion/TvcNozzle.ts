/**
 * 通用多轴铰接矢量喷口模型（TvcNozzle）。
 *
 * 物理规范（严格对齐实施计划 4.4 节）：
 * - 由 hingePoint、thrustLineAngles、nozzleAxes[] 与可选 coneLimitRad 统一表达：
 *   1) 二元俯仰喷口（单轴 [0, 1, 0]）；
 *   2) 外倾 32° 单平面喷口（如 Su-35 双发，轴 [0, cos(32°), ±sin(32°)]）；
 *   3) 轴对称全向 3D 喷口（如 F-16 AVEN / F/A-18 HARV，正交双轴 + coneLimitRad）。
 * - 矢量推力公式：
 *     F_vec = R(delta) * F_gross * (1 - k_loss * sin^2(delta_total)) * u_thrust
 *   作用于 hingePoint，绕瞬时质心产生力矩：
 *     M_vec = (r_hinge - r_cg) × F_vec
 * - 严格执行作动器刚性门禁：对每条轴按 tauSec >= 4 * dt 区分连续 RK4 状态与解析指数离散更新。
 */

import {
  clampValue,
  evaluateContinuousActuatorDerivative,
  isActuatorContinuousSafe,
  projectActuatorPosition,
  stepExactDiscreteActuator,
  type ActuatorSpec
} from '../dynamics/Actuator.js';
import { createVec3, vec3Cross, vec3Dot, vec3Sub } from '../math/vec3.js';
import {
  cleanZero,
  computeNominalThrustDirection,
  normalizeAxis,
  rotateVecAroundUnitAxis,
  type ThrustLineAngles
} from './types.js';

export interface NozzleAxisConfig {
  /** 可选轴名称（如 'pitch' / 'yaw' / 'canted'） */
  readonly name?: string;
  /** FRD 机体系下的旋转轴方向向量（构造时自动归一化） */
  readonly axis: readonly [number, number, number];
  /** 最小偏转角 (rad) */
  readonly minRad: number;
  /** 最大偏转角 (rad) */
  readonly maxRad: number;
  /** 最大偏转角速率 (rad/s) */
  readonly maxRateRadPerSec: number;
  /** 一阶时间常数 tau (s) */
  readonly tauSec: number;
}

export interface TvcNozzleConfig {
  readonly id: string;
  /** 喷口铰接点坐标（结构基准 FRD，m） */
  readonly hingePoint: readonly [number, number, number];
  /** 零偏推力线安装角（默认 0） */
  readonly thrustLineAngles?: ThrustLineAngles;
  /** 喷口偏转轴列表（按顺序依次施加 Rodrigues 旋转，可为空数组表示固定无矢量喷口） */
  readonly nozzleAxes: readonly NozzleAxisConfig[];
  /** 可选总圆锥角限幅 (rad)，用于 3D 全向喷口限制合偏转角 */
  readonly coneLimitRad?: number;
  /** 偏转推力损耗系数 k_loss >= 0，F_eff = F_gross * (1 - k_loss * sin^2(delta_total)) */
  readonly kLoss: number;
}

export interface TvcNozzleEvaluation {
  /** 偏转后单位推力方向（FRD） */
  readonly thrustDirectionBody: Float64Array;
  /** 偏转后矢量推力 F_vec（FRD，N） */
  readonly forceBodyN: Float64Array;
  /** 绕瞬时质心 r_cg 的推力矢量力矩 M_vec = (r_hinge - r_cg) × F_vec（FRD，N*m） */
  readonly momentCgNm: Float64Array;
  /** 经圆锥限幅后的总偏转角 delta_total (rad) */
  totalDeflectionRad: number;
  /** 损耗后有效推力幅值 (N) */
  effectiveThrustN: number;
  /** 偏转推力损耗比例 k_loss * sin^2(delta_total) */
  lossFraction: number;
  /** 本次计算是否触发圆锥角限幅 */
  coneLimited: boolean;
}

export function createTvcNozzleEvaluation(): TvcNozzleEvaluation {
  return {
    thrustDirectionBody: createVec3(1, 0, 0),
    forceBodyN: createVec3(),
    momentCgNm: createVec3(),
    totalDeflectionRad: 0,
    effectiveThrustN: 0,
    lossFraction: 0,
    coneLimited: false
  };
}

interface CompiledAxis {
  readonly name: string;
  readonly unitAxis: Float64Array;
  readonly spec: ActuatorSpec;
}

export class TvcNozzle {
  public readonly id: string;
  public readonly hingePoint: Float64Array;
  public readonly nominalThrustDir: Float64Array;
  public readonly axisCount: number;
  public readonly coneLimitRad: number | undefined;
  public readonly kLoss: number;

  private readonly axes: readonly CompiledAxis[];
  // 热路径预分配临时向量
  private readonly dirTmp = createVec3();
  private readonly perpTmp = createVec3();
  private readonly armTmp = createVec3();

  constructor(config: TvcNozzleConfig) {
    if (config.kLoss < 0 || config.kLoss >= 1) {
      throw new Error(`Invalid TvcNozzle kLoss (${config.kLoss}): expected [0, 1)`);
    }
    if (config.coneLimitRad !== undefined && (config.coneLimitRad <= 0 || config.coneLimitRad >= Math.PI)) {
      throw new Error(`Invalid TvcNozzle coneLimitRad (${config.coneLimitRad}): expected (0, pi)`);
    }
    this.id = config.id;
    this.hingePoint = createVec3(
      config.hingePoint[0],
      config.hingePoint[1],
      config.hingePoint[2]
    );
    this.nominalThrustDir = createVec3();
    computeNominalThrustDirection(this.nominalThrustDir, config.thrustLineAngles);
    this.coneLimitRad = config.coneLimitRad;
    this.kLoss = config.kLoss;

    const compiled: CompiledAxis[] = [];
    for (let i = 0; i < config.nozzleAxes.length; i++) {
      const ax = config.nozzleAxes[i]!;
      if (ax.minRad > ax.maxRad) {
        throw new Error(`Nozzle axis ${i} has minRad (${ax.minRad}) > maxRad (${ax.maxRad})`);
      }
      if (ax.maxRateRadPerSec < 0 || ax.tauSec < 0) {
        throw new Error(`Nozzle axis ${i} has negative rate or time constant`);
      }
      const unitAxis = createVec3();
      normalizeAxis(unitAxis, ax.axis[0], ax.axis[1], ax.axis[2]);
      compiled.push({
        name: ax.name ?? `axis_${i}`,
        unitAxis,
        spec: {
          minPos: ax.minRad,
          maxPos: ax.maxRad,
          maxRate: ax.maxRateRadPerSec,
          tauSec: ax.tauSec
        }
      });
    }
    this.axes = compiled;
    this.axisCount = compiled.length;
  }

  public getAxisSpec(axisIndex: number): ActuatorSpec {
    return this.axes[axisIndex]!.spec;
  }

  /**
   * 判定指定偏转轴在给定仿真步长 dt 下是否允许作为连续状态进入显式 RK4（tau >= 4 * dt）。
   */
  public isAxisContinuousSafe(axisIndex: number, dtSec: number): boolean {
    return isActuatorContinuousSafe(this.axes[axisIndex]!.spec.tauSec, dtSec);
  }

  /**
   * 计算各轴连续一阶作动器导数（对 tau < 4 * dt 的快轴写入 0，由步边界离散更新接管）。
   */
  public computeContinuousActuatorDerivatives(
    currentAngles: Float64Array,
    commandAngles: Float64Array,
    dtSec: number,
    outDerivatives: Float64Array,
    currentOffset = 0,
    commandOffset = 0,
    outOffset = 0
  ): void {
    for (let i = 0; i < this.axisCount; i++) {
      const spec = this.axes[i]!.spec;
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

  /**
   * 完整步末更新：
   * - 对 tau >= 4 * dt 的连续轴执行位置限幅投影 [minRad, maxRad]；
   * - 对 tau < 4 * dt 的快轴执行解析指数离散更新（无条件稳定，绝不发散）。
   */
  public finalizeStepActuators(
    anglesInOut: Float64Array,
    commandAngles: Float64Array,
    dtSec: number,
    anglesOffset = 0,
    commandOffset = 0
  ): void {
    for (let i = 0; i < this.axisCount; i++) {
      const spec = this.axes[i]!.spec;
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
   * 原地计算给定毛推力 F_gross、各轴偏转角与瞬时质心 r_cg 下的矢量推力与力矩（零堆分配）。
   */
  public evaluateInPlace(
    grossThrustN: number,
    deflectionAnglesRad: Float64Array,
    cgM: Float64Array,
    out: TvcNozzleEvaluation,
    anglesOffset = 0
  ): TvcNozzleEvaluation {
    // 1. 起始于零偏推力方向 u_thrust
    this.dirTmp[0] = this.nominalThrustDir[0]!;
    this.dirTmp[1] = this.nominalThrustDir[1]!;
    this.dirTmp[2] = this.nominalThrustDir[2]!;

    // 2. 依次沿各配置轴施加右手 Rodrigues 旋转（各轴先钳位至机械限位）
    for (let i = 0; i < this.axisCount; i++) {
      const ax = this.axes[i]!;
      const delta = clampValue(deflectionAnglesRad[anglesOffset + i]!, ax.spec.minPos, ax.spec.maxPos);
      if (delta !== 0) {
        rotateVecAroundUnitAxis(this.dirTmp, this.dirTmp, ax.unitAxis, delta);
      }
    }

    // 3. 计算与零偏推力线的总夹角 delta_total，并按需执行圆锥角限幅
    let cosTheta = clampValue(vec3Dot(this.nominalThrustDir, this.dirTmp), -1, 1);
    let totalDeflection = Math.acos(cosTheta);
    let coneLimited = false;

    if (this.coneLimitRad !== undefined && totalDeflection > this.coneLimitRad) {
      coneLimited = true;
      // 投影到垂直于 nominalThrustDir 的平面并按 coneLimitRad 重构单位向量
      const px = this.dirTmp[0]! - cosTheta * this.nominalThrustDir[0]!;
      const py = this.dirTmp[1]! - cosTheta * this.nominalThrustDir[1]!;
      const pz = this.dirTmp[2]! - cosTheta * this.nominalThrustDir[2]!;
      const pNorm = Math.hypot(px, py, pz);
      if (pNorm > 1e-15) {
        const invP = 1 / pNorm;
        this.perpTmp[0] = px * invP;
        this.perpTmp[1] = py * invP;
        this.perpTmp[2] = pz * invP;
        const cLim = Math.cos(this.coneLimitRad);
        const sLim = Math.sin(this.coneLimitRad);
        this.dirTmp[0] = this.nominalThrustDir[0]! * cLim + this.perpTmp[0]! * sLim;
        this.dirTmp[1] = this.nominalThrustDir[1]! * cLim + this.perpTmp[1]! * sLim;
        this.dirTmp[2] = this.nominalThrustDir[2]! * cLim + this.perpTmp[2]! * sLim;
        totalDeflection = this.coneLimitRad;
      }
    }

    out.thrustDirectionBody[0] = cleanZero(this.dirTmp[0]!);
    out.thrustDirectionBody[1] = cleanZero(this.dirTmp[1]!);
    out.thrustDirectionBody[2] = cleanZero(this.dirTmp[2]!);
    out.totalDeflectionRad = totalDeflection;
    out.coneLimited = coneLimited;

    // 4. 推力偏转损耗：F_eff = F_gross * (1 - k_loss * sin^2(delta_total))
    const sinTotal = Math.sin(totalDeflection);
    const lossFrac = this.kLoss * sinTotal * sinTotal;
    const clampedGross = grossThrustN > 0 ? grossThrustN : 0;
    const effThrust = clampedGross * (1 - lossFrac);

    out.lossFraction = lossFrac;
    out.effectiveThrustN = effThrust;

    out.forceBodyN[0] = cleanZero(this.dirTmp[0]! * effThrust);
    out.forceBodyN[1] = cleanZero(this.dirTmp[1]! * effThrust);
    out.forceBodyN[2] = cleanZero(this.dirTmp[2]! * effThrust);

    // 5. 动态力臂力矩：M_vec = (r_hinge - r_cg) × F_vec
    vec3Sub(this.armTmp, this.hingePoint, cgM);
    vec3Cross(out.momentCgNm, this.armTmp, out.forceBodyN);
    out.momentCgNm[0] = cleanZero(out.momentCgNm[0]!);
    out.momentCgNm[1] = cleanZero(out.momentCgNm[1]!);
    out.momentCgNm[2] = cleanZero(out.momentCgNm[2]!);

    return out;
  }
}

/**
 * 便捷工厂：构造左右对称外倾单平面喷口配置（例如 Su-35 AL-41F1S 外倾 32° 双发）。
 *
 * 约定（FRD）：
 * - 左发铰接点 [hingeXM, -halfSpanYM, hingeZM]，偏转轴 [0, cos(cant), -sin(cant)]；
 * - 右发铰接点 [hingeXM, +halfSpanYM, hingeZM]，偏转轴 [0, cos(cant), +sin(cant)]；
 * - 对称偏转 (deltaL == deltaR) 严格产生纯俯仰力矩 (M_x === 0, M_z === 0)；
 * - 差动偏转 (deltaL == +d, deltaR == -d) 产生固定几何比值的偏航/滚转耦合力矩：
 *     M_z / M_x = -(hingeXM - cgX) * sin(cant) / (halfSpanYM * cos(cant) + (hingeZM - cgZ) * sin(cant))。
 */
export function createCantedDualNozzleConfigs(params: {
  readonly idPrefix?: string;
  readonly hingeXM: number;
  readonly halfSpanYM: number;
  readonly hingeZM: number;
  readonly cantAngleRad: number;
  readonly minRad: number;
  readonly maxRad: number;
  readonly maxRateRadPerSec: number;
  readonly tauSec: number;
  readonly kLoss: number;
}): { readonly left: TvcNozzleConfig; readonly right: TvcNozzleConfig } {
  const prefix = params.idPrefix ?? 'canted_tvc';
  const c = Math.cos(params.cantAngleRad);
  const s = Math.sin(params.cantAngleRad);

  return {
    left: {
      id: `${prefix}_left`,
      hingePoint: [params.hingeXM, -params.halfSpanYM, params.hingeZM],
      nozzleAxes: [
        {
          name: 'canted_left',
          axis: [0, c, -s],
          minRad: params.minRad,
          maxRad: params.maxRad,
          maxRateRadPerSec: params.maxRateRadPerSec,
          tauSec: params.tauSec
        }
      ],
      kLoss: params.kLoss
    },
    right: {
      id: `${prefix}_right`,
      hingePoint: [params.hingeXM, params.halfSpanYM, params.hingeZM],
      nozzleAxes: [
        {
          name: 'canted_right',
          axis: [0, c, s],
          minRad: params.minRad,
          maxRad: params.maxRad,
          maxRateRadPerSec: params.maxRateRadPerSec,
          tauSec: params.tauSec
        }
      ],
      kLoss: params.kLoss
    }
  };
}
