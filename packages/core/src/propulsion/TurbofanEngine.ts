/**
 * 总推力与进气冲压分离式涡扇发动机模型（TurbofanEngine）。
 *
 * 物理规范（严格对齐实施计划 4.1 节与 4.4 节）：
 * 1. F_gross(M, h, PLA) 与 mdot_air(M, h, PLA) 严格分表存储（Hunt 3D 插值，表外钳位禁外推）；
 * 2. 进气口冲压阻力 F_ram = -mdot_air * v_air 作用于 inletPoint，
 *    产生绕瞬时质心力矩 M_ram = (r_inlet - r_cg) × F_ram；
 * 3. 包含慢车推力底限、高迎角进气畸变衰减、非线性 Spool-up 连续滞后、
 *    加力离散点火/熄火事件（仅在离散步边界更新，RK4 步内 ZOH）、SFC 与加力燃油流量；
 * 4. 输出转子角动量 H_rotor = spinDir * I_rotor * Omega * axis
 *    与转子加速反扭矩源项 I_rotor * Omega_dot（动力学方程中按 -w×H - I*Omega_dot 进入，
 *    严格符合 FRD 右手定则）。
 */

import { clampValue } from '../dynamics/Actuator.js';
import { createHuntCursor, interp1D, interp2D, interp3D, type HuntCursor } from '../math/interp.js';
import { createVec3, vec3Cross, vec3Norm, vec3Sub } from '../math/vec3.js';
import {
  createTvcNozzleEvaluation,
  type TvcNozzle,
  type TvcNozzleEvaluation
} from './TvcNozzle.js';
import {
  cleanZero,
  clearPropulsionOutput,
  normalizeAxis,
  type PropulsionFidelity,
  type PropulsionOutput
} from './types.js';

export interface Table3D {
  readonly machGrid: Float64Array;
  readonly altitudeGridM: Float64Array;
  readonly plaGrid: Float64Array;
  /** 行主序：((iMach * nAlt + iAlt) * nPla + iPla) */
  readonly values: Float64Array;
}

export interface Table2D {
  readonly machGrid: Float64Array;
  readonly altitudeGridM: Float64Array;
  /** 行主序：(iMach * nAlt + iAlt) */
  readonly values: Float64Array;
}

export interface PlaMapConfig {
  readonly throttleGrid: Float64Array;
  readonly plaValues: Float64Array;
}

export interface InletDistortionConfig {
  /** 开始出现畸变损失的来流夹角 (rad) */
  readonly alphaStartRad: number;
  /** 达到最大畸变损失的来流夹角 (rad) */
  readonly alphaFullRad: number;
  /** 最大总推力损失比例 [0, 1) */
  readonly maxThrustLossFraction: number;
  /** 最大进气流量损失比例 [0, 1)，默认与 maxThrustLossFraction 一致 */
  readonly maxMassFlowLossFraction?: number;
}

export interface SpoolDynamicsConfig {
  /** 低转速加速时间常数 (s)，通常较大（如 2.5 s） */
  readonly tauAccelIdleSec: number;
  /** 高转速加速时间常数 (s)，通常较小（如 0.8 s） */
  readonly tauAccelHighSec: number;
  /** 减速时间常数 (s) */
  readonly tauDecelSec: number;
  /** 可选最大归一化转速变化率 (1/s) */
  readonly maxRatePerSec?: number;
}

export interface AfterburnerConfig {
  /** 军用最大 PLA 边界（未点着加力时推力查表 PLA 钳位至此） */
  readonly milMaxPla: number;
  /** 触发加力点火指令的 PLA 阈值（滞回上沿） */
  readonly ignitePla: number;
  /** 触发加力熄火指令的 PLA 阈值（滞回下沿，<= ignitePla） */
  readonly extinguishPla: number;
  /** 点火延迟时间 (s) */
  readonly ignitionDelaySec: number;
  /** 允许点着加力的最低核心机 Spool 水平 [0, 1] */
  readonly minSpoolForIgnition: number;
  /** 加力满开时的附加燃油流量（kg/s，常数或 2D (M, h) 表） */
  readonly afterburnerFuelFlowKgS: number | Table2D;
}

export interface RotorConfig {
  /** 旋转组件等效转动惯量 I_rotor (kg*m^2) */
  readonly inertiaKgM2: number;
  /** 满载最大转速 (RPM) */
  readonly maxRpm: number;
  /** 慢车转速比（占 maxRpm 比例，默认 0.55） */
  readonly idleRpmRatio?: number;
  /** 转子旋转轴单位向量（FRD，通常为 [1, 0, 0]） */
  readonly axis: readonly [number, number, number];
  /** 旋向：+1 表示沿 axis 右手螺旋旋转（对 +X 轴即从后向前看顺时针），-1 表示反向 */
  readonly spinDir: 1 | -1;
}

export interface TurbofanEngineConfig {
  readonly id: string;
  readonly fidelity: PropulsionFidelity;
  readonly provenance: string;
  /** 总推力表 F_gross(M, h, PLA) (N) */
  readonly grossThrustTable: Table3D;
  /** 进气质量流量表 mdot_air(M, h, PLA) (kg/s) */
  readonly airMassFlowTable: Table3D;
  /** 海平面慢车推力底限 (N)，高空按大气密度比平滑缩放 */
  readonly idleThrustN: number;
  /** 可选油门 [0, 1] 到 PLA 映射曲线 */
  readonly plaMap?: PlaMapConfig;
  /** 干推力单位耗油率 SFC (kg/(N*s)，常数或 2D (M, h) 表) */
  readonly sfcTable: number | Table2D;
  /** 加力离散点火与附加油耗配置（无加力发动机可省略） */
  readonly afterburner?: AfterburnerConfig;
  /** 进气口坐标（结构基准 FRD，m），冲压阻力作用点 */
  readonly inletPoint: readonly [number, number, number];
  /** 可选大迎角进气畸变配置 */
  readonly inletDistortion?: InletDistortionConfig;
  /** 非线性核心机 Spool-up 动力学配置 */
  readonly spool: SpoolDynamicsConfig;
  /** 旋转转子陀螺与反扭配置 */
  readonly rotor: RotorConfig;
}

/**
 * 涡扇离散状态（仅在采样步边界更新，RK4 步内严格 ZOH）。
 */
export interface TurbofanDiscreteState {
  /** 当前锁定油门指令 [0, 1] */
  throttleCmd: number;
  /** 加力是否已点燃 */
  afterburnerLit: boolean;
  /** 加力点火请求已持续累计时间 (s) */
  abIgniteTimerSec: number;
  /** 是否有可用燃油 */
  hasFuel: boolean;
}

export function createTurbofanDiscreteState(initialThrottle = 0): TurbofanDiscreteState {
  return {
    throttleCmd: clampValue(initialThrottle, 0, 1),
    afterburnerLit: false,
    abIgniteTimerSec: 0,
    hasFuel: true
  };
}

export interface TurbofanEvalInput {
  /** 连续状态：核心机 Spool 水平 [0, 1] */
  readonly spoolState: number;
  /** 离散状态（步内 ZOH） */
  readonly discrete: TurbofanDiscreteState;
  /** 马赫数 M */
  readonly mach: number;
  /** 几何高度 h (m) */
  readonly altitudeM: number;
  /** 大气密度 rho (kg/m^3)，用于慢车底限高空缩放 */
  readonly airDensityKgM3: number;
  /** 机体系相对空气速度矢量 v_air = v_b - v_wind_b (m/s) */
  readonly airspeedBodyMS: Float64Array;
  /** 瞬时质心坐标 r_cg（结构基准 FRD，m） */
  readonly cgM: Float64Array;
}

export interface TurbofanEvalResult {
  /** 核心机连续 Spool 状态导数 ds/dt (1/s) */
  spoolDerivative: number;
  /** 有效核心机转速 Omega (rad/s) */
  rotorOmegaRadS: number;
  /** 核心机转速导数 dOmega/dt (rad/s^2) */
  rotorOmegaDotRadS2: number;
  /** 畸变后毛推力 F_gross (N) */
  grossThrustN: number;
  /** 畸变后进气流量 mdot_air (kg/s) */
  airMassFlowKgS: number;
  /** 进气畸变保留系数 [0, 1] */
  inletEfficiency: number;
  /** 燃油质量消耗率 (kg/s) */
  fuelFlowKgS: number;
  /** 进气冲压阻力 F_ram = -mdot_air * v_air (FRD, N) */
  readonly ramForceBodyN: Float64Array;
  /** 进气冲压力矩 M_ram = (r_inlet - r_cg) × F_ram (FRD, N*m) */
  readonly ramMomentCgNm: Float64Array;
  /** 转子角动量 H_rotor (FRD, N*m*s) */
  readonly rotorAngularMomentumNms: Float64Array;
  /** 转子加速反扭矩源项 I_rotor * Omega_dot (FRD, N*m) */
  readonly rotorAccelTorqueNm: Float64Array;
}

export function createTurbofanEvalResult(): TurbofanEvalResult {
  return {
    spoolDerivative: 0,
    rotorOmegaRadS: 0,
    rotorOmegaDotRadS2: 0,
    grossThrustN: 0,
    airMassFlowKgS: 0,
    inletEfficiency: 1,
    fuelFlowKgS: 0,
    ramForceBodyN: createVec3(),
    ramMomentCgNm: createVec3(),
    rotorAngularMomentumNms: createVec3(),
    rotorAccelTorqueNm: createVec3()
  };
}

const ISA_RHO_SL = 1.225;
const RPM_TO_RAD_S = (2 * Math.PI) / 60;

function smoothstep01(x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  return x * x * (3 - 2 * x);
}

function validateTable3D(name: string, t: Table3D): void {
  const expected = t.machGrid.length * t.altitudeGridM.length * t.plaGrid.length;
  if (expected <= 0 || t.values.length !== expected) {
    throw new Error(`Invalid 3D table ${name}: expected ${expected} entries, got ${t.values.length}`);
  }
}

function validateTable2D(name: string, t: Table2D): void {
  const expected = t.machGrid.length * t.altitudeGridM.length;
  if (expected <= 0 || t.values.length !== expected) {
    throw new Error(`Invalid 2D table ${name}: expected ${expected} entries, got ${t.values.length}`);
  }
}

export class TurbofanEngine {
  public readonly id: string;
  public readonly fidelity: PropulsionFidelity;
  public readonly provenance: string;
  public readonly inletPoint: Float64Array;
  public readonly rotorAxis: Float64Array;
  public readonly rotorInertiaKgM2: number;
  public readonly rotorMaxOmegaRadS: number;
  public readonly rotorIdleRpmRatio: number;
  public readonly rotorSpinDir: 1 | -1;

  private readonly config: TurbofanEngineConfig;
  private readonly maxTablePla: number;
  private readonly thrustCursor: HuntCursor = createHuntCursor(3);
  private readonly flowCursor: HuntCursor = createHuntCursor(3);
  private readonly sfcCursor: HuntCursor = createHuntCursor(2);
  private readonly abFuelCursor: HuntCursor = createHuntCursor(2);
  private readonly plaCursor: HuntCursor = createHuntCursor(1);
  private readonly armTmp = createVec3();
  private readonly nozzleEvalTmp: TvcNozzleEvaluation = createTvcNozzleEvaluation();
  private inletThrustFactorTmp = 1;
  private inletFlowFactorTmp = 1;

  constructor(config: TurbofanEngineConfig) {
    validateTable3D(`${config.id}.grossThrustTable`, config.grossThrustTable);
    validateTable3D(`${config.id}.airMassFlowTable`, config.airMassFlowTable);
    if (typeof config.sfcTable !== 'number') {
      validateTable2D(`${config.id}.sfcTable`, config.sfcTable);
    }
    if (config.afterburner && typeof config.afterburner.afterburnerFuelFlowKgS !== 'number') {
      validateTable2D(`${config.id}.afterburnerFuelFlowKgS`, config.afterburner.afterburnerFuelFlowKgS);
    }
    if (config.rotor.inertiaKgM2 < 0 || config.rotor.maxRpm < 0) {
      throw new Error(`Invalid rotor spec in ${config.id}`);
    }
    if (config.spool.tauAccelIdleSec <= 0 || config.spool.tauAccelHighSec <= 0 || config.spool.tauDecelSec <= 0) {
      throw new Error(`Invalid spool time constants in ${config.id}: must be positive`);
    }

    this.config = config;
    const plaGrid = config.grossThrustTable.plaGrid;
    this.maxTablePla = plaGrid[plaGrid.length - 1] ?? 1.0;
    this.id = config.id;
    this.fidelity = config.fidelity;
    this.provenance = config.provenance;
    this.inletPoint = createVec3(config.inletPoint[0], config.inletPoint[1], config.inletPoint[2]);
    this.rotorAxis = createVec3();
    normalizeAxis(this.rotorAxis, config.rotor.axis[0], config.rotor.axis[1], config.rotor.axis[2]);
    this.rotorInertiaKgM2 = config.rotor.inertiaKgM2;
    this.rotorMaxOmegaRadS = config.rotor.maxRpm * RPM_TO_RAD_S;
    this.rotorIdleRpmRatio = clampValue(config.rotor.idleRpmRatio ?? 0.55, 0, 1);
    this.rotorSpinDir = config.rotor.spinDir;
  }

  /** 只读加力配置视图（避免外部直接访问私有 config） */
  public get afterburnerConfig(): AfterburnerConfig | undefined {
    return this.config.afterburner;
  }

  /** 将归一化油门 [0, 1] 映射为 PLA */
  public mapThrottleToPla(throttle: number): number {
    const t = clampValue(throttle, 0, 1);
    if (!this.config.plaMap) return t;
    return interp1D(this.config.plaMap.throttleGrid, this.config.plaMap.plaValues, t, this.plaCursor, 0);
  }

  /**
   * 离散步边界更新：更新锁定油门、燃油可用状态及加力离散点火/熄火状态机。
   * 严禁在 RK4 子阶段内调用此方法。
   */
  public updateDiscreteState(
    discrete: TurbofanDiscreteState,
    throttleCmd: number,
    currentSpoolState: number,
    dtSec: number,
    hasFuel: boolean
  ): void {
    discrete.throttleCmd = clampValue(throttleCmd, 0, 1);
    discrete.hasFuel = hasFuel;

    const ab = this.config.afterburner;
    if (!ab) {
      discrete.afterburnerLit = false;
      discrete.abIgniteTimerSec = 0;
      return;
    }

    const plaCmd = this.mapThrottleToPla(discrete.throttleCmd);
    if (!hasFuel || plaCmd < ab.extinguishPla || currentSpoolState < ab.minSpoolForIgnition * 0.9) {
      discrete.afterburnerLit = false;
      discrete.abIgniteTimerSec = 0;
      return;
    }

    if (discrete.afterburnerLit) {
      return;
    }

    if (plaCmd >= ab.ignitePla && currentSpoolState >= ab.minSpoolForIgnition) {
      discrete.abIgniteTimerSec += dtSec;
      if (discrete.abIgniteTimerSec >= ab.ignitionDelaySec) {
        discrete.afterburnerLit = true;
      }
    } else {
      discrete.abIgniteTimerSec = 0;
    }
  }

  /**
   * 原地计算进气畸变保留系数（零堆分配，结果写入 inletThrustFactorTmp / inletFlowFactorTmp）。
   */
  private computeInletFactors(airspeedBodyMS: Float64Array): void {
    const dist = this.config.inletDistortion;
    if (!dist) {
      this.inletThrustFactorTmp = 1;
      this.inletFlowFactorTmp = 1;
      return;
    }
    const speed = vec3Norm(airspeedBodyMS);
    if (speed <= 1e-6) {
      this.inletThrustFactorTmp = 1;
      this.inletFlowFactorTmp = 1;
      return;
    }

    // 总来流轴向夹角 theta = acos(u / V)（大迎角及大侧滑均会引起进气道口分离畸变）
    const cosAngle = clampValue(airspeedBodyMS[0]! / speed, -1, 1);
    const totalAngle = Math.acos(cosAngle);
    if (totalAngle <= dist.alphaStartRad) {
      this.inletThrustFactorTmp = 1;
      this.inletFlowFactorTmp = 1;
      return;
    }
    const span = Math.max(1e-6, dist.alphaFullRad - dist.alphaStartRad);
    const w = smoothstep01((totalAngle - dist.alphaStartRad) / span);
    const maxFlowLoss = dist.maxMassFlowLossFraction ?? dist.maxThrustLossFraction;
    this.inletThrustFactorTmp = 1 - dist.maxThrustLossFraction * w;
    this.inletFlowFactorTmp = 1 - maxFlowLoss * w;
  }

  /**
   * 计算非线性核心机 Spool 连续导数（可在 RK4 子阶段直接调用，零堆分配）。
   */
  public computeSpoolDerivative(spoolState: number, discrete: TurbofanDiscreteState): number {
    const s = clampValue(spoolState, 0, 1);
    const plaCmd = discrete.hasFuel ? this.mapThrottleToPla(discrete.throttleCmd) : 0;
    const ab = this.config.afterburner;
    // 核心机转速在军用满推力处达到 1.0（加力段主要由尾喷管与加力燃烧室贡献推力）
    const milSpan = ab ? Math.max(1e-6, ab.milMaxPla) : 1.0;
    const sTarget = discrete.hasFuel ? clampValue(plaCmd / milSpan, 0, 1) : 0;

    const err = sTarget - s;
    const sp = this.config.spool;
    let tau: number;
    if (err >= 0) {
      // 非线性加速滞后：低转速时间常数大，高转速时间常数小
      const blend = smoothstep01(s);
      tau = sp.tauAccelIdleSec + (sp.tauAccelHighSec - sp.tauAccelIdleSec) * blend;
    } else {
      tau = sp.tauDecelSec;
    }

    let rate = err / tau;
    if (sp.maxRatePerSec !== undefined) {
      rate = clampValue(rate, -sp.maxRatePerSec, sp.maxRatePerSec);
    }
    return cleanZero(rate);
  }

  /**
   * 原地评估涡扇总推力、进气流量、冲压阻力与力矩、转子陀螺与反扭、燃油流率及 Spool 导数（零堆分配）。
   */
  public evaluateInPlace(input: TurbofanEvalInput, out: TurbofanEvalResult): TurbofanEvalResult {
    const s = clampValue(input.spoolState, 0, 1);
    const sDot = this.computeSpoolDerivative(s, input.discrete);
    out.spoolDerivative = sDot;

    // 1. 转子转速、角动量 H_rotor 与加速反扭源项 I_rotor * Omega_dot（严格遵循 FRD 右手定则）
    const omegaRange = this.rotorMaxOmegaRadS * (1 - this.rotorIdleRpmRatio);
    const omega = input.discrete.hasFuel
      ? this.rotorMaxOmegaRadS * this.rotorIdleRpmRatio + omegaRange * s
      : this.rotorMaxOmegaRadS * this.rotorIdleRpmRatio * s;
    const omegaDot = input.discrete.hasFuel
      ? omegaRange * sDot
      : this.rotorMaxOmegaRadS * this.rotorIdleRpmRatio * sDot;

    out.rotorOmegaRadS = omega;
    out.rotorOmegaDotRadS2 = omegaDot;

    const hScalar = this.rotorSpinDir * this.rotorInertiaKgM2 * omega;
    out.rotorAngularMomentumNms[0] = cleanZero(this.rotorAxis[0]! * hScalar);
    out.rotorAngularMomentumNms[1] = cleanZero(this.rotorAxis[1]! * hScalar);
    out.rotorAngularMomentumNms[2] = cleanZero(this.rotorAxis[2]! * hScalar);

    const tqScalar = this.rotorSpinDir * this.rotorInertiaKgM2 * omegaDot;
    out.rotorAccelTorqueNm[0] = cleanZero(this.rotorAxis[0]! * tqScalar);
    out.rotorAccelTorqueNm[1] = cleanZero(this.rotorAxis[1]! * tqScalar);
    out.rotorAccelTorqueNm[2] = cleanZero(this.rotorAxis[2]! * tqScalar);

    // 2. 计算查表有效 PLA（未点着加力时钳位在军用最大 PLA，无油时清零）
    const ab = this.config.afterburner;
    const plaCmd = this.mapThrottleToPla(input.discrete.throttleCmd);
    let effectivePla: number;
    let abFrac = 0;

    if (!input.discrete.hasFuel) {
      effectivePla = 0;
    } else if (ab) {
      const corePla = s * ab.milMaxPla;
      if (input.discrete.afterburnerLit && plaCmd > ab.milMaxPla) {
        effectivePla = Math.max(corePla, plaCmd);
        const abSpan = Math.max(1e-6, this.maxTablePla - ab.milMaxPla);
        abFrac = clampValue((effectivePla - ab.milMaxPla) / abSpan, 0, 1);
      } else {
        effectivePla = Math.min(corePla, ab.milMaxPla);
      }
    } else {
      effectivePla = s;
    }

    // 3. 查 F_gross(M, h, PLA) 与 mdot_air(M, h, PLA) 分离表（表外严格钳位）
    const mach = input.mach < 0 ? 0 : input.mach;
    const alt = input.altitudeM;
    this.computeInletFactors(input.airspeedBodyMS);
    const thrustFactor = this.inletThrustFactorTmp;
    const flowFactor = this.inletFlowFactorTmp;
    out.inletEfficiency = thrustFactor;

    let grossThrust = 0;
    let mdotAir = 0;
    let fuelFlow = 0;

    if (input.discrete.hasFuel) {
      const rawGross = interp3D(
        this.config.grossThrustTable.machGrid,
        this.config.grossThrustTable.altitudeGridM,
        this.config.grossThrustTable.plaGrid,
        this.config.grossThrustTable.values,
        mach,
        alt,
        effectivePla,
        this.thrustCursor,
        0
      );
      const rawFlow = interp3D(
        this.config.airMassFlowTable.machGrid,
        this.config.airMassFlowTable.altitudeGridM,
        this.config.airMassFlowTable.plaGrid,
        this.config.airMassFlowTable.values,
        mach,
        alt,
        effectivePla,
        this.flowCursor,
        0
      );

      // 慢车推力底限按大气密度比平滑缩放
      const sigma = Math.max(0.01, input.airDensityKgM3 / ISA_RHO_SL);
      const idleFloor = this.config.idleThrustN * sigma;
      grossThrust = Math.max(idleFloor, rawGross) * thrustFactor;
      mdotAir = Math.max(0, rawFlow) * flowFactor;

      // 燃油消耗率：干推力 SFC * 干段毛推力 + 加力附加油耗
      const sfc =
        typeof this.config.sfcTable === 'number'
          ? this.config.sfcTable
          : interp2D(
              this.config.sfcTable.machGrid,
              this.config.sfcTable.altitudeGridM,
              this.config.sfcTable.values,
              mach,
              alt,
              this.sfcCursor,
              0
            );
      let dryGross = grossThrust;
      if (ab && abFrac > 0) {
        const milRaw = interp3D(
          this.config.grossThrustTable.machGrid,
          this.config.grossThrustTable.altitudeGridM,
          this.config.grossThrustTable.plaGrid,
          this.config.grossThrustTable.values,
          mach,
          alt,
          ab.milMaxPla,
          this.thrustCursor,
          0
        );
        dryGross = Math.max(idleFloor, milRaw) * thrustFactor;
      }
      fuelFlow = Math.max(0, sfc * dryGross);

      if (ab && abFrac > 0) {
        const abMaxFlow =
          typeof ab.afterburnerFuelFlowKgS === 'number'
            ? ab.afterburnerFuelFlowKgS
            : interp2D(
                ab.afterburnerFuelFlowKgS.machGrid,
                ab.afterburnerFuelFlowKgS.altitudeGridM,
                ab.afterburnerFuelFlowKgS.values,
                mach,
                alt,
                this.abFuelCursor,
                0
              );
        fuelFlow += Math.max(0, abMaxFlow * abFrac);
      }
    }

    out.grossThrustN = cleanZero(grossThrust);
    out.airMassFlowKgS = cleanZero(mdotAir);
    out.fuelFlowKgS = cleanZero(fuelFlow);

    // 4. 进气口冲压阻力 F_ram = -mdot_air * v_air 及力矩 M_ram = (r_inlet - r_cg) × F_ram
    out.ramForceBodyN[0] = cleanZero(-mdotAir * input.airspeedBodyMS[0]!);
    out.ramForceBodyN[1] = cleanZero(-mdotAir * input.airspeedBodyMS[1]!);
    out.ramForceBodyN[2] = cleanZero(-mdotAir * input.airspeedBodyMS[2]!);

    vec3Sub(this.armTmp, this.inletPoint, input.cgM);
    vec3Cross(out.ramMomentCgNm, this.armTmp, out.ramForceBodyN);
    out.ramMomentCgNm[0] = cleanZero(out.ramMomentCgNm[0]!);
    out.ramMomentCgNm[1] = cleanZero(out.ramMomentCgNm[1]!);
    out.ramMomentCgNm[2] = cleanZero(out.ramMomentCgNm[2]!);

    return out;
  }

  /**
   * 组合涡扇引擎与多轴矢量喷口，将总推进输出原地写入 PropulsionOutput（零堆分配）。
   */
  public evaluateWithNozzleInPlace(
    input: TurbofanEvalInput,
    nozzle: TvcNozzle,
    nozzleAnglesRad: Float64Array,
    evalScratch: TurbofanEvalResult,
    outProp: PropulsionOutput,
    anglesOffset = 0
  ): PropulsionOutput {
    clearPropulsionOutput(outProp);
    this.evaluateInPlace(input, evalScratch);
    nozzle.evaluateInPlace(
      evalScratch.grossThrustN,
      nozzleAnglesRad,
      input.cgM,
      this.nozzleEvalTmp,
      anglesOffset
    );

    outProp.propForceBodyN[0] = this.nozzleEvalTmp.forceBodyN[0]!;
    outProp.propForceBodyN[1] = this.nozzleEvalTmp.forceBodyN[1]!;
    outProp.propForceBodyN[2] = this.nozzleEvalTmp.forceBodyN[2]!;
    outProp.propMomentCgNm[0] = this.nozzleEvalTmp.momentCgNm[0]!;
    outProp.propMomentCgNm[1] = this.nozzleEvalTmp.momentCgNm[1]!;
    outProp.propMomentCgNm[2] = this.nozzleEvalTmp.momentCgNm[2]!;

    outProp.ramForceBodyN[0] = evalScratch.ramForceBodyN[0]!;
    outProp.ramForceBodyN[1] = evalScratch.ramForceBodyN[1]!;
    outProp.ramForceBodyN[2] = evalScratch.ramForceBodyN[2]!;
    outProp.ramMomentCgNm[0] = evalScratch.ramMomentCgNm[0]!;
    outProp.ramMomentCgNm[1] = evalScratch.ramMomentCgNm[1]!;
    outProp.ramMomentCgNm[2] = evalScratch.ramMomentCgNm[2]!;

    outProp.rotorAngularMomentumNms[0] = evalScratch.rotorAngularMomentumNms[0]!;
    outProp.rotorAngularMomentumNms[1] = evalScratch.rotorAngularMomentumNms[1]!;
    outProp.rotorAngularMomentumNms[2] = evalScratch.rotorAngularMomentumNms[2]!;
    outProp.rotorAccelTorqueNm[0] = evalScratch.rotorAccelTorqueNm[0]!;
    outProp.rotorAccelTorqueNm[1] = evalScratch.rotorAccelTorqueNm[1]!;
    outProp.rotorAccelTorqueNm[2] = evalScratch.rotorAccelTorqueNm[2]!;

    outProp.fuelFlowKgS = evalScratch.fuelFlowKgS;
    outProp.grossThrustN = evalScratch.grossThrustN;
    outProp.airMassFlowKgS = evalScratch.airMassFlowKgS;
    outProp.netThrustBodyXN = cleanZero(
      this.nozzleEvalTmp.forceBodyN[0]! + evalScratch.ramForceBodyN[0]!
    );

    return outProp;
  }
}
