/**
 * 多速率 400Hz 主时钟仿真世界（SimulationWorld）。
 *
 * 严格遵循实施计划 4.1 节与 4.5 节架构契约：
 * 1. 主时钟固定 400Hz (dt_master = 0.0025s)：
 *    - 超声速验证弹每主拍推进 1 次（400Hz），三回路自驾与制导每 2 拍（200Hz）采样并 ZOH；
 *    - 战机每 2 主拍推进 1 次（200Hz），矢量飞控每 4 主拍（100Hz）采样并 ZOH，
 *      接地期间整机自动切换为 N × 200Hz（默认 800Hz）固定子步长耦合积分；
 * 2. 连续与离散状态严格分离：
 *    - 连续状态进入 RK4：6-DOF 状态、燃油/装药质量、轮胎松弛与刷毛状态、涡扇 Spool、
 *      满足 tau >= 4*dt 的一阶气动舵面/喷口/燃气舵作动器、Dryden 5 态成形滤波器；
 *    - 离散状态仅在步边界更新且步内 ZOH：飞控/自驾输出、加力点火滞回事件、
 *      确定性 SeededPRNG 采样噪声（Dryden 白噪声按 1/sqrt(dt) 缩放，禁用 Math.random）；
 * 3. 挂载分离动力学：剥离挂点质量与外挂阻力，精确继承载机 w × r_pylon 杆臂速度、
 *    可选弹射冲量与滑轨约束，并在 guidanceInhibitSec 期内锁定末制导；
 * 4. 步内相对轨迹精确三次 Hermite CPA 求解。
 */

import {
  DEFAULT_DRYDEN_OFF,
  DRYDEN_STATE_DIM,
  evaluateDrydenDerivative,
  evaluateDrydenGustBody,
  sampleDrydenNoiseZOH,
  type DrydenConfig
} from '../atmosphere/DrydenTurbulence.js';
import {
  createAtmosphereSample,
  evaluateISA1976,
  ISA_G0 as G0,
  type AtmosphereSample
} from '../atmosphere/ISA1976.js';
import {
  createAeroEvalInput,
  createAeroTelemetryLedger,
  type AeroEvalInput,
  type AeroTelemetryLedger,
  type FidelityTag
} from '../aero/types.js';
import {
  clampValue,
  evaluateContinuousActuatorDerivative,
  isActuatorContinuousSafe,
  projectActuatorPosition,
  stepExactDiscreteActuator,
  type ActuatorSpec
} from '../dynamics/Actuator.js';
import {
  SixDofBody,
  STATE_IDX_OMEGA,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VAR_MASS,
  STATE_IDX_VEL,
  type ForceMomentEvaluator,
  type SixDofLoads,
  type SixDofStepOptions
} from '../dynamics/SixDofBody.js';
import {
  FighterTvcFcs,
  type FighterFcsMode,
  type FighterFcsOutput,
  type FighterFcsStepInput,
  type FighterPilotCommand,
  type FighterTvcFcsSnapshot
} from '../fcs/FighterTvcFcs.js';
import {
  ThreeLoopAutopilot,
  type ThreeLoopAutopilotSnapshot,
  type ThreeLoopAutopilotStepInput,
  type VehicleAutopilotAccelCommand
} from '../fcs/ThreeLoopAutopilot.js';
import {
  VehicleGuidance,
  type VehicleGuidanceInput,
  type VehicleGuidanceMode,
  type VehicleGuidanceSnapshot
} from '../fcs/VehicleGuidance.js';
import {
  accumulateGearToSixDofLoads,
  createDefaultGearControl,
  type GearControlInput,
  type LandingGearOutput
} from '../gear/types.js';
import { createMassSnapshot, type MassPropertiesModel, type MassSnapshot } from '../mass/MassProperties.js';
import { SeededPRNG } from '../math/prng.js';
import { quatFromEulerZYX, quatNormalize, quatRotateBodyToNed } from '../math/quat.js';
import { FixedStepRK4 } from '../math/rk4.js';
import { createVec3, vec3Add, vec3Cross, vec3Dot, vec3Norm, vec3Sub } from '../math/vec3.js';
import {
  createJetVanesEvaluation,
  type JetVanes,
  type JetVanesEvaluation
} from '../propulsion/JetVanes.js';
import {
  createSolidRocketEvalResult,
  type SolidRocketEvalInput,
  type SolidRocketEvalResult,
  type SolidRocketMotor
} from '../propulsion/SolidRocketMotor.js';
import {
  createTurbofanDiscreteState,
  createTurbofanEvalResult,
  type TurbofanDiscreteState,
  type TurbofanEvalInput,
  type TurbofanEvalResult
} from '../propulsion/TurbofanEngine.js';
import {
  accumulatePropulsionToSixDofLoads,
  createPropulsionOutput,
  type PropulsionOutput
} from '../propulsion/types.js';
import {
  buildAirframeAeroEngine,
  buildAirframeTurbofanUnits,
  buildLandingGearFromAirframe,
  buildMassModelFromAirframe,
  buildVehiclePhysicsComponents,
  type BuiltTurbofanUnit
} from '../schema/AssetLoader.js';
import {
  airframeAssetSchema,
  type AirframeAsset,
  type SolidRocketEngineAsset,
  type VehicleAsset
} from '../schema/assetSchemas.js';
import {
  createSensorSample,
  SensorBus,
  type MutableSensorSample,
  type SensorBusInput,
  type SensorBusSnapshot,
  type SensorSample
} from '../sensors/SensorBus.js';
import {
  createTrackerMeasurement,
  TrackerSensorModel,
  type MutableTrackerMeasurement,
  type TrackerSensorSnapshot
} from '../sensors/TrackerSensor.js';
import { solveTrimLM } from '../tools/Trimmer.js';
import {
  createHermiteCpaResult,
  solveCubicHermiteCPAInPlace,
  type MutableHermiteCpaResult
} from './HermiteCPA.js';

export interface SimulationWorldConfig {
  /** 主时钟频率 (Hz)，默认 400Hz */
  readonly masterRateHz?: number;
  /** 确定性全局 PRNG 种子 */
  readonly seed?: number;
  /** 是否禁用战机起落架接地子步检测（如高空 6000m 尾旋验证） */
  readonly disableGroundContact?: boolean;
  /** 是否启用 MIL-F-8785C 连续 Dryden 大气湍流 */
  readonly enableDrydenTurbulence?: boolean;
  /** 自定义 Dryden 湍流配置（仅 enableDrydenTurbulence=true 时生效） */
  readonly drydenConfig?: Partial<DrydenConfig>;
}

export interface WorldSensorOptions {
  /** 是否注入确定性高斯测量噪声，默认 false */
  readonly noisy?: boolean;
  /** 传感器链路延迟 (s)，默认 0 */
  readonly delaySec?: number;
  /** 可选覆盖资产默认 IMU 安装坐标（结构基准 FRD，m） */
  readonly imuPositionM?: readonly [number, number, number];
  /**
   * 控制器是否直接消费偏心 IMU 比力（含 omegaDot × r + omega × (omega × r) 杆臂加速度）。
   * 默认 true；设为 false 时向控制器提供已完成质心杆臂补偿的 SensorBus 加速度观测值。
   */
  readonly useEccentricImu?: boolean;
  /** 可选独立种子（省略时由 SimulationWorld 全局 PRNG 确定性派生） */
  readonly seed?: number;
  /** 可选各通道高斯噪声标准差（SI） */
  readonly accelNoiseStdMS2?: number;
  readonly gyroNoiseStdRadS?: number;
  readonly alphaNoiseStdRad?: number;
  readonly betaNoiseStdRad?: number;
  readonly airspeedNoiseStdMS?: number;
  readonly altitudeNoiseStdM?: number;
}

export interface AddFighterOptions {
  readonly id: string;
  readonly airframe: unknown;
  readonly primaryAero: unknown;
  readonly supersonicAero?: unknown;
  readonly engines: Readonly<Record<string, unknown>>;
  readonly initialMach: number;
  readonly initialAltitudeM: number;
  readonly initialPosNedM?: readonly [number, number, number];
  readonly initialHeadingRad?: number;
  readonly initialAlphaRad?: number;
  readonly initialOmegaBodyRadS?: readonly [number, number, number];
  /** 可选初始油门 [0, 1]（不自动配平时生效） */
  readonly initialThrottle?: number;
  /** 可选初始起落架收放状态（默认 true） */
  readonly initialGearDeployed?: boolean;
  /** 是否使用 LM 自动求解平飞初始配平 */
  readonly autoTrim?: boolean;
  /** 是否启用 100Hz 离散矢量飞控 */
  readonly enableFcs?: boolean;
  /** 可选机载传感器总线配置（默认无噪零延迟） */
  readonly sensor?: WorldSensorOptions;
}

export type FighterCustomFcsHook = (
  input: FighterFcsStepInput,
  baseline: FighterFcsOutput,
  out: FighterFcsOutput
) => void;

export interface FighterRuntimeView {
  readonly id: string;
  readonly timeSec: number;
  readonly stepCount: number;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
  readonly quat: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly airspeedMS: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly altitudeAglM: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly dynamicPressurePa: number;
  readonly nzG: number;
  readonly massKg: number;
  readonly fuelMassKg: number;
  readonly fuelMaxKg: number;
  readonly activeFidelity: FidelityTag;
  readonly deltaERad: number;
  readonly deltaARad: number;
  readonly deltaRRad: number;
  readonly throttle: number;
  readonly pilotMode: FighterFcsMode;
  readonly nozzleDeflectionsRad: Float64Array;
  readonly nozzleAxisCount: number;
  readonly engineCount: number;
  readonly afterburnerLitMask: number;
  readonly spoolMean: number;
  readonly totalGrossThrustN: number;
  readonly gearDeployed: boolean;
  readonly gearContactCount: number;
  readonly storesAttachedMask: number;
  readonly ledger: AeroTelemetryLedger;
}

export interface VehicleRuntimeView {
  readonly id: string;
  readonly timeSec: number;
  readonly stepCount: number;
  readonly mounted: boolean;
  readonly onRail: boolean;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
  readonly quat: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly speedMS: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly dynamicPressurePa: number;
  readonly normalAccelG: number;
  readonly lateralAccelG: number;
  readonly motorBurning: boolean;
  readonly backPressureDeltaN: number;
  readonly jetVaneForceNormN: number;
  readonly timeSinceLaunchSec: number;
  readonly guidanceActive: boolean;
  readonly cpaReached: boolean;
  readonly bestCpaDistanceM: number;
  readonly rangeToTargetM: number;
  readonly massKg: number;
  readonly finDeltaERad: number;
  readonly finDeltaRRad: number;
  readonly finDeltaARad: number;
}

export interface TargetRuntimeView {
  readonly id: string;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
}

export interface AddTargetOptions {
  readonly id: string;
  readonly initialPosNedM: readonly [number, number, number];
  readonly initialVelNedMS: readonly [number, number, number];
  readonly accelNedMS2?: readonly [number, number, number];
}

export interface MountVehicleOptions {
  readonly id: string;
  readonly carrierId: string;
  readonly hardpointId: string;
  readonly vehicleAsset: unknown;
  readonly engineAsset: unknown;
  readonly targetId?: string;
  readonly guidanceMode?: VehicleGuidanceMode;
  /** 可选弹载传感器总线配置（默认无噪零延迟） */
  readonly sensor?: WorldSensorOptions;
}

export interface AddFreeVehicleOptions {
  readonly id: string;
  readonly vehicleAsset: unknown;
  readonly engineAsset: unknown;
  readonly initialPosNedM: readonly [number, number, number];
  readonly initialVelNedMS: readonly [number, number, number];
  readonly initialQuat?: readonly [number, number, number, number];
  readonly ignited?: boolean;
  readonly targetId?: string;
  readonly guidanceMode?: VehicleGuidanceMode;
  /** 可选弹载传感器总线配置（默认无噪零延迟） */
  readonly sensor?: WorldSensorOptions;
}

export interface TargetEntitySnapshot {
  readonly id: string;
  readonly posNedM: [number, number, number];
  readonly velNedMS: [number, number, number];
  readonly accelNedMS2: [number, number, number];
}

export interface FighterEntitySnapshot {
  readonly id: string;
  readonly state: readonly number[];
  readonly storesAttached: Readonly<Record<string, boolean>>;
  readonly pilotCommand: FighterPilotCommand;
  readonly gearControl: GearControlInput;
  readonly discreteEngines: readonly TurbofanDiscreteState[];
  readonly engineGrossThrustsN: readonly number[];
  readonly zohDrydenNoise: [number, number, number];
  readonly zohNozzleCmds: readonly (readonly number[])[];
  readonly zohDeltaECmd: number;
  readonly zohDeltaACmd: number;
  readonly zohDeltaRCmd: number;
  readonly zohThrottleCmd: number;
  readonly specificForceBodyMS2: [number, number, number];
  readonly lastOmegaDotRadS2: [number, number, number];
  readonly stepCount: number;
  readonly fcsTickCounter: number;
  readonly lastStateTimeSec?: number;
  readonly lastAlphaRad: number;
  readonly lastBetaRad: number;
  readonly lastAirspeedMS: number;
  readonly lastMach: number;
  readonly lastDynamicPressurePa: number;
  readonly lastFidelity: FidelityTag;
  readonly fcs: FighterTvcFcsSnapshot;
  readonly sensorBus: SensorBusSnapshot;
}

export interface VehicleEntitySnapshot {
  readonly id: string;
  readonly mounted: boolean;
  readonly carrierId?: string;
  readonly hardpointId?: string;
  readonly targetId?: string;
  readonly guidanceMode: VehicleGuidanceMode;
  readonly ignited: boolean;
  readonly releaseTimeSec: number;
  readonly ignitionTimeSec: number;
  readonly guidanceInhibitUntilSec: number;
  readonly onRail: boolean;
  readonly railDistanceTravelledM: number;
  readonly railRelSpeedMS: number;
  readonly railHardpointPosM: [number, number, number];
  readonly state: readonly number[];
  readonly manualAccelCmd: VehicleAutopilotAccelCommand | null;
  readonly zohDeltaECmd: number;
  readonly zohDeltaRCmd: number;
  readonly zohDeltaACmd: number;
  readonly zohVaneCmds: readonly number[];
  readonly zohDrydenNoise: [number, number, number];
  readonly prevPosNedM: [number, number, number];
  readonly prevVelNedMS: [number, number, number];
  readonly prevTgtPosNedM: [number, number, number];
  readonly prevTgtVelNedMS: [number, number, number];
  readonly specificForceBodyMS2: [number, number, number];
  readonly lastOmegaDotRadS2: [number, number, number];
  readonly lastRocketThrustN: number;
  readonly stepCount: number;
  readonly cpaReached: boolean;
  readonly bestCpaDistanceM: number | null;
  readonly lastRangeToTargetM: number | null;
  readonly prevClosingSpeedMS: number;
  readonly hadClosingApproach: boolean;
  readonly lastMotorBurning: boolean;
  readonly lastBackPressureDeltaN: number;
  readonly lastJetVaneForceNormN: number;
  readonly lastAlphaRad: number;
  readonly lastBetaRad: number;
  readonly lastSpeedMS: number;
  readonly lastMach: number;
  readonly lastDynamicPressurePa: number;
  readonly autopilot: ThreeLoopAutopilotSnapshot;
  readonly guidance: VehicleGuidanceSnapshot;
  readonly tracker: TrackerSensorSnapshot;
  readonly sensorBus: SensorBusSnapshot;
}

export interface SimulationWorldSnapshot {
  readonly version: 1;
  readonly timeSec: number;
  readonly masterTickCount: number;
  readonly masterRateHz: number;
  readonly prng: {
    readonly state: number;
    readonly hasSpareGaussian: boolean;
    readonly spareGaussian: number;
  };
  readonly targets: readonly TargetEntitySnapshot[];
  readonly fighters: readonly FighterEntitySnapshot[];
  readonly vehicles: readonly VehicleEntitySnapshot[];
}

export interface VehicleReleaseResult {
  readonly vehicleId: string;
  readonly releaseTimeSec: number;
  readonly guidanceInhibitUntilSec: number;
  readonly leverVelocityDeltaBodyMS: Float64Array;
  readonly initialPosNedM: Float64Array;
  readonly initialVelBodyMS: Float64Array;
}

export interface FighterTelemetry {
  readonly id: string;
  readonly timeSec: number;
  readonly stepCount: number;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
  readonly quat: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly airspeedMS: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly dynamicPressurePa: number;
  readonly nzG: number;
  readonly massKg: number;
  readonly activeFidelity: FidelityTag;
  readonly deltaERad: number;
  readonly deltaARad: number;
  readonly deltaRRad: number;
  readonly throttle: number;
}

export interface VehicleTelemetry {
  readonly id: string;
  readonly timeSec: number;
  readonly stepCount: number;
  readonly mounted: boolean;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
  readonly quat: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly speedMS: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly dynamicPressurePa: number;
  readonly normalAccelG: number;
  readonly lateralAccelG: number;
  readonly motorBurning: boolean;
  readonly backPressureDeltaN: number;
  readonly jetVaneForceNormN: number;
  readonly timeSinceLaunchSec: number;
  readonly guidanceActive: boolean;
  readonly cpaReached: boolean;
  readonly bestCpaDistanceM: number;
  readonly rangeToTargetM: number;
  readonly massKg: number;
}

interface TargetEntity {
  readonly id: string;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
  readonly accelNedMS2: Float64Array;
}

type Mutable<T> = { -readonly [K in keyof T]: T[K] };

interface FighterEntity {
  readonly id: string;
  readonly airframe: AirframeAsset;
  readonly massModel: MassPropertiesModel;
  readonly body: SixDofBody<FighterEntity>;
  readonly aero: ReturnType<typeof buildAirframeAeroEngine>;
  readonly units: BuiltTurbofanUnit[];
  readonly gear: ReturnType<typeof buildLandingGearFromAirframe>;
  readonly fcs: FighterTvcFcs;
  readonly sensorBus: SensorBus;
  readonly useEccentricImu: boolean;
  readonly enableFcs: boolean;

  // 联合连续状态切片偏移
  readonly tireOffset: number;
  readonly spoolOffset: number;
  readonly surfActOffset: number; // [deltaE, deltaA, deltaR]
  readonly nozzleActOffset: number;
  readonly totalNozzleAxes: number;
  readonly drydenOffset: number;
  readonly totalStateDim: number;

  readonly state: Float64Array;
  readonly posView: Float64Array;
  readonly quatView: Float64Array;
  readonly omegaView: Float64Array;
  readonly rk4: FixedStepRK4<FighterEntity>;
  readonly surfSpecs: readonly [ActuatorSpec, ActuatorSpec, ActuatorSpec];
  readonly nozzleSpecs: readonly ActuatorSpec[];
  readonly nozzleContinuousFlags: readonly boolean[];

  // 离散状态（步边界更新，步内严格 ZOH）
  pilotCommand: FighterPilotCommand;
  gearControl: GearControlInput;
  readonly discreteEngines: TurbofanDiscreteState[];
  readonly engineGrossThrustsN: Float64Array;
  readonly zohDrydenNoise: Float64Array;
  readonly zohNozzleCmds: Float64Array[];
  zohDeltaECmd: number;
  zohDeltaACmd: number;
  zohDeltaRCmd: number;
  zohThrottleCmd: number;

  // 预分配热路径工作区（零堆分配）
  readonly atm: AtmosphereSample;
  readonly aeroIn: AeroEvalInput;
  readonly ledger: AeroTelemetryLedger;
  readonly propOut: PropulsionOutput;
  readonly tfScratch: TurbofanEvalResult;
  readonly tfEvalIn: Mutable<TurbofanEvalInput>;
  readonly sixDofOptions: Mutable<SixDofStepOptions<FighterEntity>>;
  readonly gearOut: LandingGearOutput;
  readonly massSnap: MassSnapshot;
  readonly inertiaDiagTmp: Float64Array;
  readonly gustBodyTmp: Float64Array;
  readonly airVelBodyTmp: Float64Array;
  readonly velNedTmp: Float64Array;
  readonly specificForceBodyMS2: Float64Array;
  readonly lastOmegaDotRadS2: Float64Array;
  readonly nozzleDeflViews: Float64Array[];
  readonly derivScratch: Float64Array;
  readonly sensorInputScratch: Mutable<SensorBusInput>;
  readonly sensorSampleScratch: MutableSensorSample;
  readonly fcsInputScratch: Mutable<FighterFcsStepInput>;
  readonly customFcsOutScratch: FighterFcsOutput;
  readonly nozzleFlatScratch: Float64Array;
  readonly runtimeViewScratch: Mutable<FighterRuntimeView>;
  customFcsHook: FighterCustomFcsHook | null;
  outDerivRef: Float64Array | null;

  // 计数与遥测缓存
  stepCount: number;
  fcsTickCounter: number;
  lastStateTimeSec: number;
  lastAlphaRad: number;
  lastBetaRad: number;
  lastAirspeedMS: number;
  lastMach: number;
  lastDynamicPressurePa: number;
  lastFidelity: FidelityTag;
  telemetryDirty: boolean;
  tireStatesZero: boolean;
  k1CacheValid: boolean;
  k1CacheTimeSec: number;
  k1CacheStepDtSec: number;
}

interface VehicleEntity {
  readonly id: string;
  readonly vehicleAsset: VehicleAsset;
  readonly engineAsset: SolidRocketEngineAsset;
  readonly massModel: MassPropertiesModel;
  readonly body: SixDofBody<VehicleEntity>;
  readonly aero: ReturnType<typeof buildVehiclePhysicsComponents>['aeroEngine'];
  readonly motor: SolidRocketMotor;
  readonly jetVanes?: JetVanes;
  readonly autopilot: ThreeLoopAutopilot;
  readonly guidance: VehicleGuidance;
  readonly tracker: TrackerSensorModel;
  readonly sensorBus: SensorBus;
  readonly useEccentricImu: boolean;

  mounted: boolean;
  carrierId?: string;
  hardpointId?: string;
  targetId?: string;
  guidanceMode: VehicleGuidanceMode;
  ignited: boolean;
  releaseTimeSec: number;
  ignitionTimeSec: number;
  guidanceInhibitUntilSec: number;
  onRail: boolean;
  railDistanceTravelledM: number;
  railRelSpeedMS: number;
  readonly railHardpointPosM: Float64Array;

  // 联合连续状态切片偏移
  readonly finActOffset: number; // [deltaE, deltaR, deltaA]
  readonly vaneActOffset: number;
  readonly vaneCount: number;
  readonly drydenOffset: number;
  readonly totalStateDim: number;

  readonly state: Float64Array;
  readonly posView: Float64Array;
  readonly quatView: Float64Array;
  readonly omegaView: Float64Array;
  readonly rk4: FixedStepRK4<VehicleEntity>;
  readonly finSpecs: readonly [ActuatorSpec, ActuatorSpec, ActuatorSpec];
  readonly finContinuousFlags: readonly [boolean, boolean, boolean];
  readonly vaneSpecs: readonly ActuatorSpec[];
  readonly vaneContinuousFlags: readonly boolean[];

  // 离散 ZOH 控制与噪声
  manualAccelCmd: VehicleAutopilotAccelCommand | null;
  zohDeltaECmd: number;
  zohDeltaRCmd: number;
  zohDeltaACmd: number;
  readonly zohVaneCmds: Float64Array;
  readonly zohDrydenNoise: Float64Array;

  // 预分配热路径工作区（零堆分配）
  readonly atm: AtmosphereSample;
  readonly aeroIn: AeroEvalInput;
  readonly ledger: AeroTelemetryLedger;
  readonly rocketEvalIn: Mutable<SolidRocketEvalInput>;
  readonly rocketRes: SolidRocketEvalResult;
  readonly sixDofOptions: Mutable<SixDofStepOptions<VehicleEntity>>;
  readonly vaneEval?: JetVanesEvaluation;
  readonly propOut: PropulsionOutput;
  readonly massSnap: MassSnapshot;
  readonly inertiaDiagTmp: Float64Array;
  readonly gustBodyTmp: Float64Array;
  readonly airVelBodyTmp: Float64Array;
  readonly velNedTmp: Float64Array;
  readonly prevPosNedM: Float64Array;
  readonly prevVelNedMS: Float64Array;
  readonly prevTgtPosNedM: Float64Array;
  readonly prevTgtVelNedMS: Float64Array;
  readonly relPos0Tmp: Float64Array;
  readonly relVel0Tmp: Float64Array;
  readonly relPos1Tmp: Float64Array;
  readonly relVel1Tmp: Float64Array;
  readonly specificForceBodyMS2: Float64Array;
  readonly lastOmegaDotRadS2: Float64Array;
  readonly vaneDeflTmp: Float64Array;
  readonly derivScratch: Float64Array;
  readonly sensorInputScratch: Mutable<SensorBusInput>;
  readonly sensorSampleScratch: MutableSensorSample;
  readonly trackerMeasScratch: MutableTrackerMeasurement;
  readonly guidanceInputScratch: Mutable<VehicleGuidanceInput>;
  readonly zeroAccelCmd: VehicleAutopilotAccelCommand;
  readonly apInputScratch: Mutable<ThreeLoopAutopilotStepInput>;
  readonly cpaScratch: MutableHermiteCpaResult;
  readonly railArmTmp: Float64Array;
  readonly railArmNedTmp: Float64Array;
  readonly railOmegaCrossTmp: Float64Array;
  readonly railPylonVelBodyTmp: Float64Array;
  readonly railPylonVelNedTmp: Float64Array;
  readonly railFwdAxisBodyTmp: Float64Array;
  readonly railFwdNedTmp: Float64Array;
  readonly railRelVelNedTmp: Float64Array;
  readonly runtimeViewScratch: Mutable<VehicleRuntimeView>;
  outDerivRef: Float64Array | null;

  // 统计与 CPA 追踪
  stepCount: number;
  lastStateTimeSec: number;
  telemetryDirty: boolean;
  k1CacheValid: boolean;
  k1CacheTimeSec: number;
  k1CacheStepDtSec: number;
  targetRef: TargetEntity | null;
  carrierRef: FighterEntity | null;
  cpaReached: boolean;
  bestCpaDistanceM: number;
  lastRangeToTargetM: number;
  prevClosingSpeedMS: number;
  hadClosingApproach: boolean;
  lastMotorBurning: boolean;
  lastBackPressureDeltaN: number;
  lastJetVaneForceNormN: number;
  lastAlphaRad: number;
  lastBetaRad: number;
  lastSpeedMS: number;
  lastMach: number;
  lastDynamicPressurePa: number;
}

const DEFAULT_DRYDEN_MODERATE: DrydenConfig = {
  enabled: true,
  sigmaU: 1.5,
  sigmaV: 1.5,
  sigmaW: 1.5,
  lengthU: 533.4,
  lengthV: 533.4,
  lengthW: 533.4,
  vMin: 15.0
};

export class SimulationWorld {
  public readonly masterRateHz: number;
  public readonly masterDtSec: number;
  public readonly disableGroundContact: boolean;
  public readonly drydenConfig: DrydenConfig;

  private readonly prng: SeededPRNG;
  private readonly fighters = new Map<string, FighterEntity>();
  private readonly vehicles = new Map<string, VehicleEntity>();
  private readonly targets = new Map<string, TargetEntity>();
  private readonly fighterList: FighterEntity[] = [];
  private readonly vehicleList: VehicleEntity[] = [];
  private readonly targetList: TargetEntity[] = [];

  private masterTickCount = 0;
  public timeSec = 0;

  constructor(config: SimulationWorldConfig = {}) {
    this.masterRateHz = config.masterRateHz ?? 400;
    this.masterDtSec = 1 / this.masterRateHz;
    this.disableGroundContact = config.disableGroundContact ?? false;
    this.prng = new SeededPRNG(config.seed ?? 42);

    if (config.enableDrydenTurbulence) {
      this.drydenConfig = {
        ...DEFAULT_DRYDEN_MODERATE,
        ...config.drydenConfig,
        enabled: true
      };
    } else {
      this.drydenConfig = DEFAULT_DRYDEN_OFF;
    }
  }

  public addTarget(opts: AddTargetOptions): string {
    const existing = this.targets.get(opts.id);
    if (existing) {
      existing.posNedM[0] = opts.initialPosNedM[0];
      existing.posNedM[1] = opts.initialPosNedM[1];
      existing.posNedM[2] = opts.initialPosNedM[2];
      existing.velNedMS[0] = opts.initialVelNedMS[0];
      existing.velNedMS[1] = opts.initialVelNedMS[1];
      existing.velNedMS[2] = opts.initialVelNedMS[2];
      if (opts.accelNedMS2) {
        existing.accelNedMS2[0] = opts.accelNedMS2[0];
        existing.accelNedMS2[1] = opts.accelNedMS2[1];
        existing.accelNedMS2[2] = opts.accelNedMS2[2];
      } else {
        existing.accelNedMS2.fill(0);
      }
      return opts.id;
    }
    const tgt: TargetEntity = {
      id: opts.id,
      posNedM: createVec3(opts.initialPosNedM[0], opts.initialPosNedM[1], opts.initialPosNedM[2]),
      velNedMS: createVec3(opts.initialVelNedMS[0], opts.initialVelNedMS[1], opts.initialVelNedMS[2]),
      accelNedMS2: opts.accelNedMS2
        ? createVec3(opts.accelNedMS2[0], opts.accelNedMS2[1], opts.accelNedMS2[2])
        : createVec3()
    };
    this.targets.set(opts.id, tgt);
    this.targetList.push(tgt);
    for (let i = 0; i < this.vehicleList.length; i++) {
      const veh = this.vehicleList[i]!;
      if (veh.targetId === opts.id) {
        veh.targetRef = tgt;
      }
    }
    return opts.id;
  }

  public addFighter(opts: AddFighterOptions): string {
    const airframe = airframeAssetSchema.parse(opts.airframe);
    const massModel = buildMassModelFromAirframe(airframe);
    const body = new SixDofBody<FighterEntity>(massModel);
    const aero = buildAirframeAeroEngine(airframe, opts.primaryAero, opts.supersonicAero);
    const units = buildAirframeTurbofanUnits(airframe, opts.engines);
    const gear = buildLandingGearFromAirframe(airframe);
    const fcs = new FighterTvcFcs(airframe, units);

    const fighterDt = this.masterDtSec * 2; // 200Hz (0.005s)
    const sensorOpts = opts.sensor;
    const derivedSensorSeed = Math.floor(this.prng.nextUniform() * 1e9) + 1;
    const sensorBus = new SensorBus({
      imuPositionM: sensorOpts?.imuPositionM ?? airframe.imuPosition,
      delaySec: sensorOpts?.delaySec ?? 0,
      noisy: sensorOpts?.noisy ?? false,
      seed: sensorOpts?.seed ?? derivedSensorSeed,
      accelNoiseStdMS2: sensorOpts?.accelNoiseStdMS2,
      gyroNoiseStdRadS: sensorOpts?.gyroNoiseStdRadS,
      alphaNoiseStdRad: sensorOpts?.alphaNoiseStdRad,
      betaNoiseStdRad: sensorOpts?.betaNoiseStdRad,
      airspeedNoiseStdMS: sensorOpts?.airspeedNoiseStdMS,
      altitudeNoiseStdM: sensorOpts?.altitudeNoiseStdM
    });

    const tireOffset = body.stateDim;
    const spoolOffset = tireOffset + gear.continuousStateDim;
    const surfActOffset = spoolOffset + units.length;
    const nozzleActOffset = surfActOffset + 3;

    const nozzleSpecs: ActuatorSpec[] = [];
    const nozzleContinuousFlags: boolean[] = [];
    const nozzleDeflViews: Float64Array[] = [];
    const zohNozzleCmds: Float64Array[] = [];
    let totalNozzleAxes = 0;
    for (let i = 0; i < units.length; i++) {
      const nz = units[i]!.nozzle;
      nozzleDeflViews.push(new Float64Array(nz.axisCount));
      zohNozzleCmds.push(new Float64Array(nz.axisCount));
      for (let j = 0; j < nz.axisCount; j++) {
        const sp = nz.getAxisSpec(j);
        nozzleSpecs.push(sp);
        nozzleContinuousFlags.push(isActuatorContinuousSafe(sp.tauSec, fighterDt));
        totalNozzleAxes++;
      }
    }

    const drydenOffset = nozzleActOffset + totalNozzleAxes;
    const totalStateDim = drydenOffset + DRYDEN_STATE_DIM;

    const state = new Float64Array(totalStateDim);
    state.set(body.createState(), 0);
    const posView = state.subarray(STATE_IDX_POS, STATE_IDX_POS + 3);
    const quatView = state.subarray(STATE_IDX_QUAT, STATE_IDX_QUAT + 4);
    const omegaView = state.subarray(STATE_IDX_OMEGA, STATE_IDX_OMEGA + 3);

    const atm = evaluateISA1976(opts.initialAltitudeM, createAtmosphereSample());
    const vt = opts.initialMach * atm.speedOfSoundMS;
    const heading = opts.initialHeadingRad ?? 0;

    // 默认初始平飞状态
    const isGroundStart = !opts.autoTrim && opts.initialMach < 0.05;
    let alphaInit = opts.initialAlphaRad ?? (isGroundStart ? 0 : 0.04);
    let throttleInit = opts.initialThrottle !== undefined
      ? clampValue(opts.initialThrottle, 0, 1)
      : (isGroundStart ? 0.0 : 0.45);
    let deltaEInit = isGroundStart ? 0 : -0.02;

    if (opts.autoTrim) {
      const trimSol = this.solveFighterLevelTrim(
        body,
        aero,
        units,
        opts.initialMach,
        opts.initialAltitudeM,
        gear.config.groundNedZM
      );
      if (trimSol) {
        alphaInit = opts.initialAlphaRad ?? trimSol.alphaRad;
        throttleInit = opts.initialThrottle !== undefined
          ? clampValue(opts.initialThrottle, 0, 1)
          : trimSol.throttle;
        deltaEInit = trimSol.deltaERad;
      }
    }

    const posInit = opts.initialPosNedM ?? [0, 0, -opts.initialAltitudeM];
    state[STATE_IDX_POS] = posInit[0];
    state[STATE_IDX_POS + 1] = posInit[1];
    state[STATE_IDX_POS + 2] = posInit[2];
    quatFromEulerZYX(state, 0, alphaInit, heading, STATE_IDX_QUAT);
    state[STATE_IDX_VEL] = vt * Math.cos(alphaInit);
    state[STATE_IDX_VEL + 1] = 0;
    state[STATE_IDX_VEL + 2] = vt * Math.sin(alphaInit);
    if (opts.initialOmegaBodyRadS) {
      state[STATE_IDX_OMEGA] = opts.initialOmegaBodyRadS[0];
      state[STATE_IDX_OMEGA + 1] = opts.initialOmegaBodyRadS[1];
      state[STATE_IDX_OMEGA + 2] = opts.initialOmegaBodyRadS[2];
    }

    // 初始化发动机转速与加力稳态
    const discreteEngines: TurbofanDiscreteState[] = [];
    for (let i = 0; i < units.length; i++) {
      const eng = units[i]!.engine;
      const ds = createTurbofanDiscreteState(throttleInit);
      const pla = eng.mapThrottleToPla(throttleInit);
      const initSpool = clampValue(pla, 0, 1);
      // 推进一个长步以初始化稳态加力点着状态（避免读取私有 config）
      eng.updateDiscreteState(ds, throttleInit, initSpool, 10.0, true);
      discreteEngines.push(ds);
      state[spoolOffset + i] = initSpool;
    }

    // 初始化气动舵面连续位置
    state[surfActOffset] = deltaEInit;
    state[surfActOffset + 1] = 0;
    state[surfActOffset + 2] = 0;

    fcs.initializeTrim(deltaEInit, throttleInit);

    const pilotCommand: FighterPilotCommand = {
      mode: 'normal',
      pitchStick: 0,
      rollStick: 0,
      yawPedal: 0,
      throttle: throttleInit
    };
    const airVelBodyTmp = createVec3();
    const velNedTmp = createVec3();
    const specificForceBodyMS2 = createVec3(0, 0, -G0);
    const lastOmegaDotRadS2 = createVec3();
    const massSnap = createMassSnapshot();
    const inertiaDiagTmp = createVec3();
    const engineGrossThrustsN = new Float64Array(units.length);
    const sensorSampleScratch = createSensorSample();

    const sensorInputScratch: Mutable<SensorBusInput> = {
      timeSec: this.timeSec,
      accelCgBodyMS2: specificForceBodyMS2,
      omegaBodyRadS: omegaView,
      omegaDotBodyRadS2: lastOmegaDotRadS2,
      cgM: massSnap.cgM,
      airspeedMS: vt,
      alphaRad: alphaInit,
      betaRad: 0,
      mach: opts.initialMach,
      altitudeM: -state[STATE_IDX_POS + 2]!,
      dynamicPressurePa: 0.5 * atm.densityKgM3 * vt * vt,
      quat: quatView,
      posNedM: posView,
      velNedMS: velNedTmp
    };

    const fcsInputScratch: Mutable<FighterFcsStepInput> = {
      dtSec: fighterDt * 2,
      pilot: pilotCommand,
      airspeedMS: vt,
      alphaRad: alphaInit,
      betaRad: 0,
      mach: opts.initialMach,
      dynamicPressurePa: 0.5 * atm.densityKgM3 * vt * vt,
      nzG: 1,
      omegaBodyRadS: sensorSampleScratch.omegaBodyRadS,
      quat: sensorSampleScratch.quat,
      cgM: massSnap.cgM,
      inertiaDiagKgM2: inertiaDiagTmp,
      engineGrossThrustsN
    };

    const tfEvalIn: Mutable<TurbofanEvalInput> = {
      spoolState: 0,
      discrete: discreteEngines[0]!,
      mach: opts.initialMach,
      altitudeM: opts.initialAltitudeM,
      airDensityKgM3: atm.densityKgM3,
      airspeedBodyMS: airVelBodyTmp,
      cgM: massSnap.cgM
    };

    const customFcsOutScratch: FighterFcsOutput = {
      deltaECmdRad: deltaEInit,
      deltaACmdRad: 0,
      deltaRCmdRad: 0,
      throttleCmd: throttleInit,
      nozzleAngleCmdsRad: units.map((u) => new Float64Array(u.nozzle.axisCount))
    };
    const nozzleFlatScratch = new Float64Array(Math.max(1, totalNozzleAxes));
    const ledger = createAeroTelemetryLedger();
    const initialGearCtrl = createDefaultGearControl({
      deployed: opts.initialGearDeployed ?? true
    });
    const runtimeViewScratch: Mutable<FighterRuntimeView> = {
      id: opts.id,
      timeSec: this.timeSec,
      stepCount: 0,
      posNedM: posView,
      velNedMS: velNedTmp,
      quat: quatView,
      omegaBodyRadS: omegaView,
      airspeedMS: vt,
      mach: opts.initialMach,
      altitudeM: -state[STATE_IDX_POS + 2]!,
      altitudeAglM: Math.max(0, gear.config.groundNedZM - state[STATE_IDX_POS + 2]!),
      alphaRad: alphaInit,
      betaRad: 0,
      dynamicPressurePa: 0.5 * atm.densityKgM3 * vt * vt,
      nzG: 1,
      massKg: 0,
      fuelMassKg: 0,
      fuelMaxKg: 0,
      activeFidelity: 'placeholder',
      deltaERad: deltaEInit,
      deltaARad: 0,
      deltaRRad: 0,
      throttle: throttleInit,
      pilotMode: pilotCommand.mode,
      nozzleDeflectionsRad: nozzleFlatScratch,
      nozzleAxisCount: totalNozzleAxes,
      engineCount: units.length,
      afterburnerLitMask: 0,
      spoolMean: 0,
      totalGrossThrustN: 0,
      gearDeployed: initialGearCtrl.deployed,
      gearContactCount: 0,
      storesAttachedMask: 0,
      ledger
    };

    const entity: FighterEntity = {
      id: opts.id,
      airframe,
      massModel,
      body,
      aero,
      units,
      gear,
      fcs,
      sensorBus,
      useEccentricImu: sensorOpts?.useEccentricImu ?? true,
      enableFcs: opts.enableFcs ?? false,
      tireOffset,
      spoolOffset,
      surfActOffset,
      nozzleActOffset,
      totalNozzleAxes,
      drydenOffset,
      totalStateDim,
      state,
      posView,
      quatView,
      omegaView,
      rk4: new FixedStepRK4<FighterEntity>(totalStateDim),
      surfSpecs: [
        airframe.actuators.elevator,
        airframe.actuators.aileron,
        airframe.actuators.rudder
      ],
      nozzleSpecs,
      nozzleContinuousFlags,
      pilotCommand,
      gearControl: initialGearCtrl,
      discreteEngines,
      engineGrossThrustsN,
      zohDrydenNoise: createVec3(),
      zohNozzleCmds,
      zohDeltaECmd: deltaEInit,
      zohDeltaACmd: 0,
      zohDeltaRCmd: 0,
      zohThrottleCmd: throttleInit,
      atm: createAtmosphereSample(),
      aeroIn: createAeroEvalInput(),
      ledger,
      propOut: createPropulsionOutput(),
      tfScratch: createTurbofanEvalResult(),
      tfEvalIn,
      sixDofOptions: {
        gravityMode: 'inverse_square',
        discreteCtx: undefined as unknown as FighterEntity,
        evaluator: this.fighterLoadsEvaluator
      },
      gearOut: gear.createOutput(),
      massSnap,
      inertiaDiagTmp,
      gustBodyTmp: createVec3(),
      airVelBodyTmp,
      velNedTmp,
      specificForceBodyMS2,
      lastOmegaDotRadS2,
      nozzleDeflViews,
      derivScratch: new Float64Array(totalStateDim),
      sensorInputScratch,
      sensorSampleScratch,
      fcsInputScratch,
      customFcsOutScratch,
      nozzleFlatScratch,
      runtimeViewScratch,
      customFcsHook: null,
      outDerivRef: null,
      stepCount: 0,
      fcsTickCounter: 0,
      lastStateTimeSec: this.timeSec,
      lastAlphaRad: alphaInit,
      lastBetaRad: 0,
      lastAirspeedMS: vt,
      lastMach: opts.initialMach,
      lastDynamicPressurePa: 0.5 * atm.densityKgM3 * vt * vt,
      lastFidelity: 'placeholder',
      telemetryDirty: false,
      tireStatesZero: !initialGearCtrl.deployed,
      k1CacheValid: false,
      k1CacheTimeSec: Number.NaN,
      k1CacheStepDtSec: Number.NaN
    };
    (entity.sixDofOptions as Mutable<SixDofStepOptions<FighterEntity>>).discreteCtx = entity;

    // 评估一次初始快照刷新 activeFidelity 与 specificForce
    this.evaluateFighterDerivative(this.timeSec, entity.state, entity.derivScratch, entity);

    this.fighters.set(opts.id, entity);
    this.fighterList.push(entity);
    for (let i = 0; i < this.vehicleList.length; i++) {
      const veh = this.vehicleList[i]!;
      if (veh.carrierId === opts.id) {
        veh.carrierRef = entity;
      }
    }
    return opts.id;
  }

  private solveFighterLevelTrim(
    body: SixDofBody<FighterEntity>,
    aero: ReturnType<typeof buildAirframeAeroEngine>,
    units: readonly BuiltTurbofanUnit[],
    mach: number,
    altitudeM: number,
    groundNedZM = 0
  ): { alphaRad: number; throttle: number; deltaERad: number } | null {
    const atm = evaluateISA1976(altitudeM, createAtmosphereSample());
    const vt = mach * atm.speedOfSoundMS;
    const st = body.createState();
    const deriv = new Float64Array(body.stateDim);
    const aeroIn = createAeroEvalInput();
    const ledger = createAeroTelemetryLedger();
    const propOut = createPropulsionOutput();
    const tfScratch = createTurbofanEvalResult();
    const zeroDefls = units.map((u) => new Float64Array(u.nozzle.axisCount));
    const airVelBody = createVec3();

    const evalRes = (alpha: number, throttle: number, deltaE: number, outR: Float64Array) => {
      st[STATE_IDX_POS] = 0;
      st[STATE_IDX_POS + 1] = 0;
      st[STATE_IDX_POS + 2] = -altitudeM;
      quatFromEulerZYX(st, 0, alpha, 0, STATE_IDX_QUAT);
      st[STATE_IDX_VEL] = vt * Math.cos(alpha);
      st[STATE_IDX_VEL + 1] = 0;
      st[STATE_IDX_VEL + 2] = vt * Math.sin(alpha);
      st[STATE_IDX_OMEGA] = 0;
      st[STATE_IDX_OMEGA + 1] = 0;
      st[STATE_IDX_OMEGA + 2] = 0;

      const ds = createTurbofanDiscreteState(throttle);
      const pla = units[0]!.engine.mapThrottleToPla(throttle);
      const spool = clampValue(pla, 0, 1);
      units[0]!.engine.updateDiscreteState(ds, throttle, spool, 10.0, true);

      body.computeDerivative(0, st, deriv, {
        gravityMode: 'inverse_square',
        discreteCtx: undefined as unknown as FighterEntity,
        evaluator: (_t, s, mass, _ctx, outLoads) => {
          const u = s[STATE_IDX_VEL]!;
          const v = s[STATE_IDX_VEL + 1]!;
          const w = s[STATE_IDX_VEL + 2]!;
          const speed = Math.hypot(u, v, w);
          aeroIn.airspeedMS = speed;
          aeroIn.alphaRad = Math.atan2(w, Math.max(u, 1e-6));
          aeroIn.betaRad = Math.asin(clampValue(v / Math.max(speed, 1e-6), -1, 1));
          aeroIn.alphaDotRadS = 0;
          aeroIn.mach = speed / atm.speedOfSoundMS;
          aeroIn.densityKgM3 = atm.densityKgM3;
          aeroIn.altitudeAglM = Math.max(0, groundNedZM - s[STATE_IDX_POS + 2]!);
          aeroIn.pRadS = 0;
          aeroIn.qRadS = 0;
          aeroIn.rRadS = 0;
          aeroIn.deltaERad = deltaE;
          aeroIn.deltaARad = 0;
          aeroIn.deltaRRad = 0;
          aeroIn.powerOn = true;
          aeroIn.cgM.set(mass.cgM);
          aero.evaluate(aeroIn, ledger);
          vec3Add(outLoads.forceBodyN, outLoads.forceBodyN, ledger.forceBodyN);
          vec3Add(outLoads.momentCgNm, outLoads.momentCgNm, ledger.momentCgNm);

          airVelBody[0] = u;
          airVelBody[1] = v;
          airVelBody[2] = w;
          for (let i = 0; i < units.length; i++) {
            units[i]!.engine.evaluateWithNozzleInPlace(
              {
                spoolState: spool,
                discrete: ds,
                mach: speed / atm.speedOfSoundMS,
                altitudeM,
                airDensityKgM3: atm.densityKgM3,
                airspeedBodyMS: airVelBody,
                cgM: mass.cgM
              },
              units[i]!.nozzle,
              zeroDefls[i]!,
              tfScratch,
              propOut
            );
            accumulatePropulsionToSixDofLoads(propOut, outLoads);
          }
        }
      });

      outR[0] = deriv[STATE_IDX_VEL]! / G0;
      outR[1] = deriv[STATE_IDX_VEL + 2]! / G0;
      outR[2] = deriv[STATE_IDX_OMEGA + 1]!;
    };

    const trim = solveTrimLM(
      (z, outR) => evalRes(z[0]!, z[1]!, z[2]!, outR),
      {
        initialGuess: [5 * (Math.PI / 180), 0.45, -2 * (Math.PI / 180)],
        residualDim: 3,
        lowerBounds: [-8 * (Math.PI / 180), 0.01, -24 * (Math.PI / 180)],
        upperBounds: [24 * (Math.PI / 180), 0.99, 10 * (Math.PI / 180)],
        tolerance: 1e-8,
        maxIterations: 80
      }
    );

    if (!trim.converged && trim.maxAbsResidual > 1e-3) {
      return null;
    }
    return {
      alphaRad: trim.solution[0]!,
      throttle: trim.solution[1]!,
      deltaERad: trim.solution[2]!
    };
  }

  public mountVehicleOnFighter(opts: MountVehicleOptions): string {
    const carrier = this.fighters.get(opts.carrierId);
    if (!carrier) {
      throw new Error(`Carrier fighter "${opts.carrierId}" not found`);
    }

    // 挂载质量与外挂阻力生效
    carrier.massModel.setStoreAttached(opts.hardpointId, true);
    carrier.aero.setStoreAttached(opts.hardpointId, true);
    carrier.k1CacheValid = false;
    carrier.telemetryDirty = true;

    const veh = this.createVehicleEntity({
      id: opts.id,
      vehicleAsset: opts.vehicleAsset,
      engineAsset: opts.engineAsset,
      mounted: true,
      carrierId: opts.carrierId,
      hardpointId: opts.hardpointId,
      targetId: opts.targetId,
      guidanceMode: opts.guidanceMode ?? 'direct_apn',
      ignited: false,
      sensor: opts.sensor
    });

    this.vehicles.set(opts.id, veh);
    this.vehicleList.push(veh);
    return opts.id;
  }

  public addFreeVehicle(opts: AddFreeVehicleOptions): string {
    const veh = this.createVehicleEntity({
      id: opts.id,
      vehicleAsset: opts.vehicleAsset,
      engineAsset: opts.engineAsset,
      mounted: false,
      targetId: opts.targetId,
      guidanceMode: opts.guidanceMode ?? 'manual_accel',
      ignited: opts.ignited ?? true,
      sensor: opts.sensor
    });

    veh.state[STATE_IDX_POS] = opts.initialPosNedM[0];
    veh.state[STATE_IDX_POS + 1] = opts.initialPosNedM[1];
    veh.state[STATE_IDX_POS + 2] = opts.initialPosNedM[2];

    const vx = opts.initialVelNedMS[0];
    const vy = opts.initialVelNedMS[1];
    const vz = opts.initialVelNedMS[2];
    const speed = Math.hypot(vx, vy, vz);

    if (opts.initialQuat) {
      veh.state[STATE_IDX_QUAT] = opts.initialQuat[0];
      veh.state[STATE_IDX_QUAT + 1] = opts.initialQuat[1];
      veh.state[STATE_IDX_QUAT + 2] = opts.initialQuat[2];
      veh.state[STATE_IDX_QUAT + 3] = opts.initialQuat[3];
      quatNormalize(veh.state, veh.state, STATE_IDX_QUAT, STATE_IDX_QUAT);
    } else {
      const yaw = Math.atan2(vy, vx);
      const pitch = Math.asin(clampValue(-vz / Math.max(speed, 1e-6), -1, 1));
      quatFromEulerZYX(veh.state, 0, pitch, yaw, STATE_IDX_QUAT);
    }

    veh.state[STATE_IDX_VEL] = speed;
    veh.state[STATE_IDX_VEL + 1] = 0;
    veh.state[STATE_IDX_VEL + 2] = 0;

    veh.releaseTimeSec = this.timeSec;
    veh.ignitionTimeSec = this.timeSec;
    veh.guidanceInhibitUntilSec = this.timeSec;
    veh.onRail = false;
    veh.railDistanceTravelledM = veh.vehicleAsset.launchDynamics.railLengthM;
    veh.railRelSpeedMS = 0;
    veh.prevPosNedM.set(opts.initialPosNedM);
    veh.prevVelNedMS.set(opts.initialVelNedMS);

    this.evaluateVehicleDerivative(this.timeSec, veh.state, veh.derivScratch, veh);
    this.vehicles.set(opts.id, veh);
    this.vehicleList.push(veh);
    return opts.id;
  }

  private createVehicleEntity(params: {
    id: string;
    vehicleAsset: unknown;
    engineAsset: unknown;
    mounted: boolean;
    carrierId?: string;
    hardpointId?: string;
    targetId?: string;
    guidanceMode: VehicleGuidanceMode;
    ignited: boolean;
    sensor?: WorldSensorOptions;
  }): VehicleEntity {
    const comp = buildVehiclePhysicsComponents(params.vehicleAsset, params.engineAsset);
    const body = new SixDofBody<VehicleEntity>(comp.massModel);
    const dtVeh = this.masterDtSec; // 400Hz (0.0025s)

    const finActOffset = body.stateDim;
    const vaneActOffset = finActOffset + 3;
    const vaneCount = comp.jetVanes?.vaneCount ?? 0;
    const drydenOffset = vaneActOffset + vaneCount;
    const totalStateDim = drydenOffset + DRYDEN_STATE_DIM;

    const state = new Float64Array(totalStateDim);
    state.set(body.createState(), 0);
    const posView = state.subarray(STATE_IDX_POS, STATE_IDX_POS + 3);
    const quatView = state.subarray(STATE_IDX_QUAT, STATE_IDX_QUAT + 4);
    const omegaView = state.subarray(STATE_IDX_OMEGA, STATE_IDX_OMEGA + 3);

    const finSpecs: [ActuatorSpec, ActuatorSpec, ActuatorSpec] = [
      comp.vehicle.finActuators.pitch,
      comp.vehicle.finActuators.yaw,
      comp.vehicle.finActuators.roll
    ];
    const finContinuousFlags: [boolean, boolean, boolean] = [
      isActuatorContinuousSafe(finSpecs[0].tauSec, dtVeh),
      isActuatorContinuousSafe(finSpecs[1].tauSec, dtVeh),
      isActuatorContinuousSafe(finSpecs[2].tauSec, dtVeh)
    ];

    const vaneSpecs: ActuatorSpec[] = [];
    const vaneContinuousFlags: boolean[] = [];
    if (comp.engineAsset.jetVanes) {
      for (const v of comp.engineAsset.jetVanes.vanes) {
        vaneSpecs.push(v.actuator);
        vaneContinuousFlags.push(isActuatorContinuousSafe(v.actuator.tauSec, dtVeh));
      }
    }

    const autopilot = new ThreeLoopAutopilot({
      vehicle: comp.vehicle,
      engineAsset: comp.engineAsset
    });

    const guidance = new VehicleGuidance({
      mode: params.guidanceMode,
      maxAccelG: comp.vehicle.nzLimit.positiveG
    });

    const tracker = new TrackerSensorModel(comp.vehicle.trackerSensor);
    const sensorOpts = params.sensor;
    const derivedSensorSeed = Math.floor(this.prng.nextUniform() * 1e9) + 7;
    const sensorBus = new SensorBus({
      imuPositionM: sensorOpts?.imuPositionM ?? comp.vehicle.imuPosition,
      delaySec: sensorOpts?.delaySec ?? 0,
      noisy: sensorOpts?.noisy ?? false,
      seed: sensorOpts?.seed ?? derivedSensorSeed,
      accelNoiseStdMS2: sensorOpts?.accelNoiseStdMS2,
      gyroNoiseStdRadS: sensorOpts?.gyroNoiseStdRadS,
      alphaNoiseStdRad: sensorOpts?.alphaNoiseStdRad,
      betaNoiseStdRad: sensorOpts?.betaNoiseStdRad,
      airspeedNoiseStdMS: sensorOpts?.airspeedNoiseStdMS,
      altitudeNoiseStdM: sensorOpts?.altitudeNoiseStdM
    });

    const massSnap = createMassSnapshot();
    const inertiaDiagTmp = createVec3();
    const velNedTmp = createVec3();
    const prevPosNedM = createVec3();
    const prevVelNedMS = createVec3();
    const specificForceBodyMS2 = createVec3();
    const lastOmegaDotRadS2 = createVec3();
    const sensorSampleScratch = createSensorSample();
    const trackerMeasScratch = createTrackerMeasurement(comp.vehicle.trackerSensor.fidelityTier);
    const zeroAccelCmd: VehicleAutopilotAccelCommand = {
      normalAccelCmdMS2: 0,
      lateralAccelCmdMS2: 0,
      rollRateCmdRadS: 0
    };

    const rocketEvalIn: Mutable<SolidRocketEvalInput> = {
      ignited: params.ignited,
      burnElapsedSec: 0,
      remainingPropellantKg: 0,
      ambientPressurePa: 101325,
      cgM: massSnap.cgM
    };

    const sensorInputScratch: Mutable<SensorBusInput> = {
      timeSec: this.timeSec,
      accelCgBodyMS2: specificForceBodyMS2,
      omegaBodyRadS: omegaView,
      omegaDotBodyRadS2: lastOmegaDotRadS2,
      cgM: massSnap.cgM,
      airspeedMS: 0,
      alphaRad: 0,
      betaRad: 0,
      mach: 0,
      altitudeM: 0,
      dynamicPressurePa: 0,
      quat: quatView,
      posNedM: prevPosNedM,
      velNedMS: prevVelNedMS
    };

    const guidanceInputScratch: Mutable<VehicleGuidanceInput> = {
      timeSinceLaunchSec: 0,
      guidanceActive: false,
      selfPosNedM: sensorSampleScratch.posNedM,
      selfVelNedMS: sensorSampleScratch.velNedMS,
      selfQuat: sensorSampleScratch.quat,
      tracker: trackerMeasScratch,
      targetAccelEstNedMS2: undefined
    };

    const apInputScratch: Mutable<ThreeLoopAutopilotStepInput> = {
      dtSec: dtVeh * 2,
      command: zeroAccelCmd,
      accelBodyMS2: sensorSampleScratch.imuAccelBodyMS2,
      omegaBodyRadS: sensorSampleScratch.omegaBodyRadS,
      airspeedMS: 0,
      mach: 0,
      dynamicPressurePa: 0,
      massKg: 1,
      inertiaDiagKgM2: inertiaDiagTmp,
      cgXM: 0,
      cgM: massSnap.cgM,
      rocketThrustN: 0
    };

    const entity: VehicleEntity = {
      id: params.id,
      vehicleAsset: comp.vehicle,
      engineAsset: comp.engineAsset,
      massModel: comp.massModel,
      body,
      aero: comp.aeroEngine,
      motor: comp.motor,
      jetVanes: comp.jetVanes,
      autopilot,
      guidance,
      tracker,
      sensorBus,
      useEccentricImu: sensorOpts?.useEccentricImu ?? true,
      mounted: params.mounted,
      carrierId: params.carrierId,
      hardpointId: params.hardpointId,
      targetId: params.targetId,
      guidanceMode: params.guidanceMode,
      ignited: params.ignited,
      releaseTimeSec: 0,
      ignitionTimeSec: 0,
      guidanceInhibitUntilSec: 0,
      onRail: false,
      railDistanceTravelledM: 0,
      railRelSpeedMS: 0,
      railHardpointPosM: createVec3(),
      finActOffset,
      vaneActOffset,
      vaneCount,
      drydenOffset,
      totalStateDim,
      state,
      posView,
      quatView,
      omegaView,
      rk4: new FixedStepRK4<VehicleEntity>(totalStateDim),
      finSpecs,
      finContinuousFlags,
      vaneSpecs,
      vaneContinuousFlags,
      manualAccelCmd: null,
      zohDeltaECmd: 0,
      zohDeltaRCmd: 0,
      zohDeltaACmd: 0,
      zohVaneCmds: new Float64Array(vaneCount),
      zohDrydenNoise: createVec3(),
      atm: createAtmosphereSample(),
      aeroIn: createAeroEvalInput(),
      ledger: createAeroTelemetryLedger(),
      rocketEvalIn,
      rocketRes: createSolidRocketEvalResult(),
      sixDofOptions: {
        gravityMode: 'inverse_square',
        discreteCtx: undefined as unknown as VehicleEntity,
        evaluator: this.vehicleLoadsEvaluator
      },
      vaneEval: vaneCount > 0 ? createJetVanesEvaluation(vaneCount) : undefined,
      propOut: createPropulsionOutput(),
      massSnap,
      inertiaDiagTmp,
      gustBodyTmp: createVec3(),
      airVelBodyTmp: createVec3(),
      velNedTmp,
      prevPosNedM,
      prevVelNedMS,
      prevTgtPosNedM: createVec3(),
      prevTgtVelNedMS: createVec3(),
      relPos0Tmp: createVec3(),
      relVel0Tmp: createVec3(),
      relPos1Tmp: createVec3(),
      relVel1Tmp: createVec3(),
      specificForceBodyMS2,
      lastOmegaDotRadS2,
      vaneDeflTmp: new Float64Array(vaneCount),
      derivScratch: new Float64Array(totalStateDim),
      sensorInputScratch,
      sensorSampleScratch,
      trackerMeasScratch,
      guidanceInputScratch,
      zeroAccelCmd,
      apInputScratch,
      cpaScratch: createHermiteCpaResult(),
      railArmTmp: createVec3(),
      railArmNedTmp: createVec3(),
      railOmegaCrossTmp: createVec3(),
      railPylonVelBodyTmp: createVec3(),
      railPylonVelNedTmp: createVec3(),
      railFwdAxisBodyTmp: createVec3(1, 0, 0),
      railFwdNedTmp: createVec3(),
      railRelVelNedTmp: createVec3(),
      runtimeViewScratch: {
        id: params.id,
        timeSec: this.timeSec,
        stepCount: 0,
        mounted: params.mounted,
        onRail: false,
        posNedM: posView,
        velNedMS: velNedTmp,
        quat: quatView,
        omegaBodyRadS: omegaView,
        speedMS: 0,
        mach: 0,
        altitudeM: 0,
        alphaRad: 0,
        betaRad: 0,
        dynamicPressurePa: 0,
        normalAccelG: 0,
        lateralAccelG: 0,
        motorBurning: false,
        backPressureDeltaN: 0,
        jetVaneForceNormN: 0,
        timeSinceLaunchSec: 0,
        guidanceActive: false,
        cpaReached: false,
        bestCpaDistanceM: Infinity,
        rangeToTargetM: Infinity,
        massKg: 0,
        finDeltaERad: 0,
        finDeltaRRad: 0,
        finDeltaARad: 0
      },
      outDerivRef: null,
      stepCount: 0,
      lastStateTimeSec: this.timeSec,
      telemetryDirty: false,
      k1CacheValid: false,
      k1CacheTimeSec: Number.NaN,
      k1CacheStepDtSec: Number.NaN,
      targetRef: params.targetId ? (this.targets.get(params.targetId) ?? null) : null,
      carrierRef: params.carrierId ? (this.fighters.get(params.carrierId) ?? null) : null,
      cpaReached: false,
      bestCpaDistanceM: Infinity,
      lastRangeToTargetM: Infinity,
      prevClosingSpeedMS: 0,
      hadClosingApproach: false,
      lastMotorBurning: false,
      lastBackPressureDeltaN: 0,
      lastJetVaneForceNormN: 0,
      lastAlphaRad: 0,
      lastBetaRad: 0,
      lastSpeedMS: 0,
      lastMach: 0,
      lastDynamicPressurePa: 0
    };
    (entity.sixDofOptions as Mutable<SixDofStepOptions<VehicleEntity>>).discreteCtx = entity;
    return entity;
  }

  public releaseVehicle(vehicleId: string): VehicleReleaseResult {
    const veh = this.vehicles.get(vehicleId);
    if (!veh) {
      throw new Error(`Vehicle "${vehicleId}" not found`);
    }
    if (!veh.mounted || !veh.carrierId || !veh.hardpointId) {
      throw new Error(`Vehicle "${vehicleId}" is not mounted on a carrier`);
    }
    const carrier = this.fighters.get(veh.carrierId);
    if (!carrier) {
      throw new Error(`Carrier "${veh.carrierId}" not found`);
    }

    const hp = carrier.airframe.hardpoints.find((h) => h.id === veh.hardpointId);
    if (!hp) {
      throw new Error(`Hardpoint "${veh.hardpointId}" not found on carrier "${carrier.id}"`);
    }

    // 1. 计算挂点相对载机当前质心的力臂与 w × r 速度增量
    const carrierMassBefore = carrier.body.evaluateMass(carrier.state, carrier.massSnap);
    veh.railHardpointPosM[0] = hp.positionM[0];
    veh.railHardpointPosM[1] = hp.positionM[1];
    veh.railHardpointPosM[2] = hp.positionM[2];
    const rPylon = createVec3(hp.positionM[0], hp.positionM[1], hp.positionM[2]);
    const rArm = createVec3();
    vec3Sub(rArm, rPylon, carrierMassBefore.cgM);

    const leverVelDelta = createVec3();
    vec3Cross(leverVelDelta, carrier.state, rArm, 0, STATE_IDX_OMEGA, 0);

    // 2. 剥离载机外挂质量与气动外挂阻力
    carrier.massModel.setStoreAttached(veh.hardpointId, false);
    carrier.aero.setStoreAttached(veh.hardpointId, false);

    // 3. 计算验证弹分离初始位置、姿态与速度（含可选弹射冲量）
    const rArmNed = createVec3();
    quatRotateBodyToNed(rArmNed, carrier.state, rArm, 0, STATE_IDX_QUAT, 0);

    veh.state[STATE_IDX_POS] = carrier.state[STATE_IDX_POS]! + rArmNed[0]!;
    veh.state[STATE_IDX_POS + 1] = carrier.state[STATE_IDX_POS + 1]! + rArmNed[1]!;
    veh.state[STATE_IDX_POS + 2] = carrier.state[STATE_IDX_POS + 2]! + rArmNed[2]!;

    for (let i = 0; i < 4; i++) {
      veh.state[STATE_IDX_QUAT + i] = carrier.state[STATE_IDX_QUAT + i]!;
    }
    quatNormalize(veh.state, veh.state, STATE_IDX_QUAT, STATE_IDX_QUAT);

    const vehMass0 = veh.body.evaluateMass(veh.state, veh.massSnap).totalMassKg;
    const ejectDeltaVz =
      veh.vehicleAsset.launchDynamics.ejectionImpulseNs > 0
        ? veh.vehicleAsset.launchDynamics.ejectionImpulseNs / Math.max(vehMass0, 1)
        : 0;

    veh.state[STATE_IDX_VEL] = carrier.state[STATE_IDX_VEL]! + leverVelDelta[0]!;
    veh.state[STATE_IDX_VEL + 1] = carrier.state[STATE_IDX_VEL + 1]! + leverVelDelta[1]!;
    veh.state[STATE_IDX_VEL + 2] = carrier.state[STATE_IDX_VEL + 2]! + leverVelDelta[2]! + ejectDeltaVz;

    // 继承载机角速度（若为滑轨发射，离轨阶段将由滑轨约束滚转与横向偏移）
    veh.state[STATE_IDX_OMEGA] = carrier.state[STATE_IDX_OMEGA]!;
    veh.state[STATE_IDX_OMEGA + 1] = carrier.state[STATE_IDX_OMEGA + 1]!;
    veh.state[STATE_IDX_OMEGA + 2] = carrier.state[STATE_IDX_OMEGA + 2]!;

    veh.mounted = false;
    veh.ignited = true;
    veh.releaseTimeSec = this.timeSec;
    veh.ignitionTimeSec = this.timeSec;
    veh.guidanceInhibitUntilSec = this.timeSec + veh.vehicleAsset.launchDynamics.guidanceInhibitSec;
    veh.onRail = veh.vehicleAsset.launchDynamics.railLengthM > 0;
    veh.railDistanceTravelledM = 0;
    veh.railRelSpeedMS = 0;

    // 初始化 CPA 追踪缓存
    veh.prevPosNedM[0] = veh.state[STATE_IDX_POS]!;
    veh.prevPosNedM[1] = veh.state[STATE_IDX_POS + 1]!;
    veh.prevPosNedM[2] = veh.state[STATE_IDX_POS + 2]!;
    quatRotateBodyToNed(veh.prevVelNedMS, veh.state, veh.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

    if (veh.targetId) {
      const tgt = this.targets.get(veh.targetId);
      if (tgt) {
        veh.prevTgtPosNedM.set(tgt.posNedM);
        veh.prevTgtVelNedMS.set(tgt.velNedMS);
        vec3Sub(veh.relPos0Tmp, veh.prevPosNedM, tgt.posNedM);
        veh.bestCpaDistanceM = vec3Norm(veh.relPos0Tmp);
        veh.lastRangeToTargetM = veh.bestCpaDistanceM;
      }
    }

    veh.lastStateTimeSec = this.timeSec;
    veh.telemetryDirty = false;
    veh.k1CacheValid = false;
    veh.carrierRef = carrier;
    veh.targetRef = veh.targetId ? (this.targets.get(veh.targetId) ?? null) : null;
    this.evaluateVehicleDerivative(this.timeSec, veh.state, veh.derivScratch, veh);
    carrier.k1CacheValid = false;
    carrier.telemetryDirty = true;

    return {
      vehicleId: veh.id,
      releaseTimeSec: veh.releaseTimeSec,
      guidanceInhibitUntilSec: veh.guidanceInhibitUntilSec,
      leverVelocityDeltaBodyMS: leverVelDelta,
      initialPosNedM: createVec3(
        veh.state[STATE_IDX_POS]!,
        veh.state[STATE_IDX_POS + 1]!,
        veh.state[STATE_IDX_POS + 2]!
      ),
      initialVelBodyMS: createVec3(
        veh.state[STATE_IDX_VEL]!,
        veh.state[STATE_IDX_VEL + 1]!,
        veh.state[STATE_IDX_VEL + 2]!
      )
    };
  }

  public setFighterPilotCommand(fighterId: string, cmd: FighterPilotCommand): void {
    const f = this.fighters.get(fighterId);
    if (!f) {
      throw new Error(`Fighter "${fighterId}" not found`);
    }
    f.pilotCommand = cmd;
  }

  public setFighterGearControl(fighterId: string, ctrl: GearControlInput): void {
    const f = this.fighters.get(fighterId);
    if (!f) {
      throw new Error(`Fighter "${fighterId}" not found`);
    }
    f.gearControl = ctrl;
    f.k1CacheValid = false;
    if (ctrl.deployed) {
      f.tireStatesZero = false;
    }
  }

  public setFighterFcsOverride(fighterId: string, hook: FighterCustomFcsHook | null): void {
    const f = this.fighters.get(fighterId);
    if (!f) {
      throw new Error(`Fighter "${fighterId}" not found`);
    }
    f.customFcsHook = hook;
  }

  public getFighterIds(): readonly string[] {
    return this.fighterList.map((f) => f.id);
  }

  public getVehicleIds(): readonly string[] {
    return this.vehicleList.map((v) => v.id);
  }

  public getTargetIds(): readonly string[] {
    return this.targetList.map((t) => t.id);
  }

  private ensureFighterTelemetryFresh(f: FighterEntity): void {
    if (f.telemetryDirty) {
      f.k1CacheValid = false;
      this.evaluateFighterDerivative(f.lastStateTimeSec, f.state, f.derivScratch, f);
      f.telemetryDirty = false;
      f.k1CacheValid = true;
      f.k1CacheTimeSec = f.lastStateTimeSec;
      f.k1CacheStepDtSec = f.sixDofOptions.stepDtSec ?? 0;
    }
  }

  private ensureVehicleTelemetryFresh(v: VehicleEntity): void {
    if (v.telemetryDirty) {
      v.k1CacheValid = false;
      this.evaluateVehicleDerivative(v.lastStateTimeSec, v.state, v.derivScratch, v);
      v.telemetryDirty = false;
      v.k1CacheValid = true;
      v.k1CacheTimeSec = v.lastStateTimeSec;
      v.k1CacheStepDtSec = v.sixDofOptions.stepDtSec ?? 0;
    }
  }

  private checkFighterTireStatesZero(f: FighterEntity): boolean {
    const off = f.tireOffset;
    const dim = f.gear.continuousStateDim;
    for (let i = 0; i < dim; i++) {
      const val = f.state[off + i]!;
      if (val !== 0) {
        if (Math.abs(val) < 1e-15) {
          f.state[off + i] = 0;
        } else {
          return false;
        }
      }
    }
    return true;
  }

  /**
   * 零堆分配读取战机实时扩展遥测视图（直接引用预分配缓冲区，供 Worker 60Hz 打包）。
   */
  public getFighterRuntimeView(fighterId: string): FighterRuntimeView {
    const f = this.fighters.get(fighterId);
    if (!f) throw new Error(`Fighter "${fighterId}" not found`);
    this.ensureFighterTelemetryFresh(f);
    const mass = f.body.evaluateMass(f.state, f.massSnap);
    quatRotateBodyToNed(f.velNedTmp, f.state, f.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

    let fuelMassKg = 0;
    let fuelMaxKg = 0;
    for (let i = 0; i < f.massModel.variableMassCount; i++) {
      fuelMassKg += Math.max(0, f.state[STATE_IDX_VAR_MASS + i]!);
      fuelMaxKg += f.airframe.fuelTanks[i]?.maxMassKg ?? 0;
    }

    let abMask = 0;
    let spoolSum = 0;
    let totalGrossThrustN = 0;
    for (let i = 0; i < f.units.length; i++) {
      if (f.discreteEngines[i]!.afterburnerLit) {
        abMask |= 1 << i;
      }
      spoolSum += f.state[f.spoolOffset + i]!;
      totalGrossThrustN += f.engineGrossThrustsN[i]!;
    }

    for (let k = 0; k < f.totalNozzleAxes; k++) {
      f.nozzleFlatScratch[k] = f.state[f.nozzleActOffset + k]!;
    }

    let storesMask = 0;
    for (let s = 0; s < f.massModel.stores.length; s++) {
      if (f.massModel.stores[s]!.attached) {
        storesMask |= 1 << s;
      }
    }

    const view = f.runtimeViewScratch;
    view.timeSec = this.timeSec;
    view.stepCount = f.stepCount;
    view.airspeedMS = f.lastAirspeedMS;
    view.mach = f.lastMach;
    view.altitudeM = -f.state[STATE_IDX_POS + 2]!;
    view.altitudeAglM = Math.max(0, f.gear.config.groundNedZM - f.state[STATE_IDX_POS + 2]!);
    view.alphaRad = f.lastAlphaRad;
    view.betaRad = f.lastBetaRad;
    view.dynamicPressurePa = f.lastDynamicPressurePa;
    view.nzG = -f.specificForceBodyMS2[2]! / G0;
    view.massKg = mass.totalMassKg;
    view.fuelMassKg = fuelMassKg;
    view.fuelMaxKg = fuelMaxKg;
    view.activeFidelity = f.lastFidelity;
    view.deltaERad = f.state[f.surfActOffset]!;
    view.deltaARad = f.state[f.surfActOffset + 1]!;
    view.deltaRRad = f.state[f.surfActOffset + 2]!;
    view.throttle = f.zohThrottleCmd;
    view.pilotMode = f.pilotCommand.mode;
    view.afterburnerLitMask = abMask;
    view.spoolMean = f.units.length > 0 ? spoolSum / f.units.length : 0;
    view.totalGrossThrustN = totalGrossThrustN;
    view.gearDeployed = f.gearControl.deployed;
    view.gearContactCount = f.gearOut.contactCount;
    view.storesAttachedMask = storesMask;
    return view;
  }

  /**
   * 零堆分配读取验证弹实时遥测视图。
   */
  public getVehicleRuntimeView(vehicleId: string): VehicleRuntimeView {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    if (!v.mounted) {
      this.ensureVehicleTelemetryFresh(v);
    }
    const mass = v.body.evaluateMass(v.state, v.massSnap);
    quatRotateBodyToNed(v.velNedTmp, v.state, v.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    const ay = v.specificForceBodyMS2[1]!;
    const az = v.specificForceBodyMS2[2]!;
    const view = v.runtimeViewScratch;
    view.timeSec = this.timeSec;
    view.stepCount = v.stepCount;
    view.mounted = v.mounted;
    view.onRail = v.onRail;
    view.speedMS = v.lastSpeedMS;
    view.mach = v.lastMach;
    view.altitudeM = -v.state[STATE_IDX_POS + 2]!;
    view.alphaRad = v.lastAlphaRad;
    view.betaRad = v.lastBetaRad;
    view.dynamicPressurePa = v.lastDynamicPressurePa;
    view.normalAccelG = -az / G0;
    view.lateralAccelG = Math.hypot(ay, az) / G0;
    view.motorBurning = v.lastMotorBurning;
    view.backPressureDeltaN = v.lastBackPressureDeltaN;
    view.jetVaneForceNormN = v.lastJetVaneForceNormN;
    view.timeSinceLaunchSec = v.mounted ? 0 : Math.max(0, this.timeSec - v.releaseTimeSec);
    view.guidanceActive = this.isVehicleGuidanceActive(v.id);
    view.cpaReached = v.cpaReached;
    view.bestCpaDistanceM = v.bestCpaDistanceM;
    view.rangeToTargetM = v.lastRangeToTargetM;
    view.massKg = mass.totalMassKg;
    view.finDeltaERad = v.state[v.finActOffset]!;
    view.finDeltaRRad = v.state[v.finActOffset + 1]!;
    view.finDeltaARad = v.state[v.finActOffset + 2]!;
    return view;
  }

  public getTargetRuntimeView(targetId: string): TargetRuntimeView {
    const t = this.targets.get(targetId);
    if (!t) throw new Error(`Target "${targetId}" not found`);
    return t;
  }

  public setVehicleAutopilotAccelCommand(
    vehicleId: string,
    cmd: VehicleAutopilotAccelCommand
  ): void {
    const v = this.vehicles.get(vehicleId);
    if (!v) {
      throw new Error(`Vehicle "${vehicleId}" not found`);
    }
    v.manualAccelCmd = cmd;
  }

  public getFighterMassKg(fighterId: string): number {
    const f = this.fighters.get(fighterId);
    if (!f) throw new Error(`Fighter "${fighterId}" not found`);
    return f.body.evaluateMass(f.state, f.massSnap).totalMassKg;
  }

  public getFighterStepCount(fighterId: string): number {
    const f = this.fighters.get(fighterId);
    if (!f) throw new Error(`Fighter "${fighterId}" not found`);
    return f.stepCount;
  }

  public getVehicleStepCount(vehicleId: string): number {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    return v.stepCount;
  }

  public isVehicleGuidanceActive(vehicleId: string): boolean {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    if (v.mounted) return false;
    return this.timeSec >= v.guidanceInhibitUntilSec - 1e-12;
  }

  public isVehicleOnRail(vehicleId: string): boolean {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    return v.onRail;
  }

  public getVehicleRailDistanceM(vehicleId: string): number {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    return v.railDistanceTravelledM;
  }

  public getFighterSensorSample(fighterId: string): SensorSample {
    const f = this.fighters.get(fighterId);
    if (!f) throw new Error(`Fighter "${fighterId}" not found`);
    return f.sensorSampleScratch;
  }

  public getVehicleSensorSample(vehicleId: string): SensorSample {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    return v.sensorSampleScratch;
  }

  /**
   * 导出 1 Hz 完整世界状态快照（纯 JSON 可序列化结构，覆盖连续与离散状态、PRNG、传感器队列与控制器状态）。
   */
  public exportSnapshot(): SimulationWorldSnapshot {
    const targetSnaps: TargetEntitySnapshot[] = [];
    for (let i = 0; i < this.targetList.length; i++) {
      const t = this.targetList[i]!;
      targetSnaps.push({
        id: t.id,
        posNedM: [t.posNedM[0]!, t.posNedM[1]!, t.posNedM[2]!],
        velNedMS: [t.velNedMS[0]!, t.velNedMS[1]!, t.velNedMS[2]!],
        accelNedMS2: [t.accelNedMS2[0]!, t.accelNedMS2[1]!, t.accelNedMS2[2]!]
      });
    }

    const fighterSnaps: FighterEntitySnapshot[] = [];
    for (let i = 0; i < this.fighterList.length; i++) {
      const f = this.fighterList[i]!;
      this.ensureFighterTelemetryFresh(f);
      const storesAttached: Record<string, boolean> = {};
      for (let s = 0; s < f.massModel.stores.length; s++) {
        const st = f.massModel.stores[s]!;
        storesAttached[st.id] = st.attached;
      }
      const discreteEnginesSnap: TurbofanDiscreteState[] = [];
      for (let e = 0; e < f.discreteEngines.length; e++) {
        const de = f.discreteEngines[e]!;
        discreteEnginesSnap.push({
          throttleCmd: de.throttleCmd,
          afterburnerLit: de.afterburnerLit,
          abIgniteTimerSec: de.abIgniteTimerSec,
          hasFuel: de.hasFuel
        });
      }
      const zohNozzleCmdsSnap: number[][] = [];
      for (let u = 0; u < f.zohNozzleCmds.length; u++) {
        zohNozzleCmdsSnap.push(Array.from(f.zohNozzleCmds[u]!));
      }

      fighterSnaps.push({
        id: f.id,
        state: Array.from(f.state),
        storesAttached,
        pilotCommand: { ...f.pilotCommand },
        gearControl: { ...f.gearControl },
        discreteEngines: discreteEnginesSnap,
        engineGrossThrustsN: Array.from(f.engineGrossThrustsN),
        zohDrydenNoise: [f.zohDrydenNoise[0]!, f.zohDrydenNoise[1]!, f.zohDrydenNoise[2]!],
        zohNozzleCmds: zohNozzleCmdsSnap,
        zohDeltaECmd: f.zohDeltaECmd,
        zohDeltaACmd: f.zohDeltaACmd,
        zohDeltaRCmd: f.zohDeltaRCmd,
        zohThrottleCmd: f.zohThrottleCmd,
        specificForceBodyMS2: [
          f.specificForceBodyMS2[0]!,
          f.specificForceBodyMS2[1]!,
          f.specificForceBodyMS2[2]!
        ],
        lastOmegaDotRadS2: [
          f.lastOmegaDotRadS2[0]!,
          f.lastOmegaDotRadS2[1]!,
          f.lastOmegaDotRadS2[2]!
        ],
        stepCount: f.stepCount,
        fcsTickCounter: f.fcsTickCounter,
        lastStateTimeSec: f.lastStateTimeSec,
        lastAlphaRad: f.lastAlphaRad,
        lastBetaRad: f.lastBetaRad,
        lastAirspeedMS: f.lastAirspeedMS,
        lastMach: f.lastMach,
        lastDynamicPressurePa: f.lastDynamicPressurePa,
        lastFidelity: f.lastFidelity,
        fcs: f.fcs.exportSnapshot(),
        sensorBus: f.sensorBus.exportSnapshot()
      });
    }

    const vehicleSnaps: VehicleEntitySnapshot[] = [];
    for (let i = 0; i < this.vehicleList.length; i++) {
      const v = this.vehicleList[i]!;
      if (!v.mounted) {
        this.ensureVehicleTelemetryFresh(v);
      }
      vehicleSnaps.push({
        id: v.id,
        mounted: v.mounted,
        carrierId: v.carrierId,
        hardpointId: v.hardpointId,
        targetId: v.targetId,
        guidanceMode: v.guidanceMode,
        ignited: v.ignited,
        releaseTimeSec: v.releaseTimeSec,
        ignitionTimeSec: v.ignitionTimeSec,
        guidanceInhibitUntilSec: v.guidanceInhibitUntilSec,
        onRail: v.onRail,
        railDistanceTravelledM: v.railDistanceTravelledM,
        railRelSpeedMS: v.railRelSpeedMS,
        railHardpointPosM: [
          v.railHardpointPosM[0]!,
          v.railHardpointPosM[1]!,
          v.railHardpointPosM[2]!
        ],
        state: Array.from(v.state),
        manualAccelCmd: v.manualAccelCmd ? { ...v.manualAccelCmd } : null,
        zohDeltaECmd: v.zohDeltaECmd,
        zohDeltaRCmd: v.zohDeltaRCmd,
        zohDeltaACmd: v.zohDeltaACmd,
        zohVaneCmds: Array.from(v.zohVaneCmds),
        zohDrydenNoise: [v.zohDrydenNoise[0]!, v.zohDrydenNoise[1]!, v.zohDrydenNoise[2]!],
        prevPosNedM: [v.prevPosNedM[0]!, v.prevPosNedM[1]!, v.prevPosNedM[2]!],
        prevVelNedMS: [v.prevVelNedMS[0]!, v.prevVelNedMS[1]!, v.prevVelNedMS[2]!],
        prevTgtPosNedM: [v.prevTgtPosNedM[0]!, v.prevTgtPosNedM[1]!, v.prevTgtPosNedM[2]!],
        prevTgtVelNedMS: [v.prevTgtVelNedMS[0]!, v.prevTgtVelNedMS[1]!, v.prevTgtVelNedMS[2]!],
        specificForceBodyMS2: [
          v.specificForceBodyMS2[0]!,
          v.specificForceBodyMS2[1]!,
          v.specificForceBodyMS2[2]!
        ],
        lastOmegaDotRadS2: [
          v.lastOmegaDotRadS2[0]!,
          v.lastOmegaDotRadS2[1]!,
          v.lastOmegaDotRadS2[2]!
        ],
        lastRocketThrustN: v.rocketRes.thrustN,
        stepCount: v.stepCount,
        cpaReached: v.cpaReached,
        bestCpaDistanceM: Number.isFinite(v.bestCpaDistanceM) ? v.bestCpaDistanceM : null,
        lastRangeToTargetM: Number.isFinite(v.lastRangeToTargetM) ? v.lastRangeToTargetM : null,
        prevClosingSpeedMS: v.prevClosingSpeedMS,
        hadClosingApproach: v.hadClosingApproach,
        lastMotorBurning: v.lastMotorBurning,
        lastBackPressureDeltaN: v.lastBackPressureDeltaN,
        lastJetVaneForceNormN: v.lastJetVaneForceNormN,
        lastAlphaRad: v.lastAlphaRad,
        lastBetaRad: v.lastBetaRad,
        lastSpeedMS: v.lastSpeedMS,
        lastMach: v.lastMach,
        lastDynamicPressurePa: v.lastDynamicPressurePa,
        autopilot: v.autopilot.exportSnapshot(),
        guidance: v.guidance.exportSnapshot(),
        tracker: v.tracker.exportSnapshot(),
        sensorBus: v.sensorBus.exportSnapshot()
      });
    }

    return {
      version: 1,
      timeSec: this.timeSec,
      masterTickCount: this.masterTickCount,
      masterRateHz: this.masterRateHz,
      prng: this.prng.getState(),
      targets: targetSnaps,
      fighters: fighterSnaps,
      vehicles: vehicleSnaps
    };
  }

  /**
   * 从 1 Hz 完整世界状态快照精确恢复仿真世界（恢复后续跑与连续运行逐位一致）。
   */
  public importSnapshot(snapshot: SimulationWorldSnapshot): void {
    if (snapshot.version !== 1) {
      throw new Error(`Unsupported SimulationWorldSnapshot version: ${String(snapshot.version)}`);
    }
    if (snapshot.masterRateHz !== this.masterRateHz) {
      throw new Error(
        `SimulationWorldSnapshot masterRateHz mismatch: expected ${this.masterRateHz}, got ${snapshot.masterRateHz}`
      );
    }

    // 原子预校验：在修改任何世界状态前完成全部实体与维度校验，失败时保持原世界完全未污染
    for (let i = 0; i < snapshot.fighters.length; i++) {
      const fs = snapshot.fighters[i]!;
      const f = this.fighters.get(fs.id);
      if (!f) {
        throw new Error(`Fighter "${fs.id}" not found in SimulationWorld during importSnapshot`);
      }
      if (fs.state.length !== f.state.length) {
        throw new Error(
          `Fighter "${fs.id}" state length mismatch: expected ${f.state.length}, got ${fs.state.length}`
        );
      }
      if (fs.discreteEngines.length !== f.discreteEngines.length) {
        throw new Error(`Fighter "${fs.id}" engine count mismatch during importSnapshot`);
      }
      if (fs.zohNozzleCmds.length !== f.zohNozzleCmds.length) {
        throw new Error(`Fighter "${fs.id}" nozzle command unit count mismatch during importSnapshot`);
      }
      for (let u = 0; u < f.zohNozzleCmds.length; u++) {
        if (fs.zohNozzleCmds[u]!.length !== f.zohNozzleCmds[u]!.length) {
          throw new Error(`Fighter "${fs.id}" nozzle axis count mismatch at unit ${u} during importSnapshot`);
        }
      }
      if (fs.fcs.output.nozzleAngleCmdsRad.length !== f.fcs.output.nozzleAngleCmdsRad.length) {
        throw new Error(`Fighter "${fs.id}" FCS nozzle unit count mismatch during importSnapshot`);
      }
      for (let u = 0; u < f.fcs.output.nozzleAngleCmdsRad.length; u++) {
        if (fs.fcs.output.nozzleAngleCmdsRad[u]!.length !== f.fcs.output.nozzleAngleCmdsRad[u]!.length) {
          throw new Error(`Fighter "${fs.id}" FCS nozzle axis count mismatch at unit ${u} during importSnapshot`);
        }
      }
      if (fs.sensorBus.ring.length > 32 || fs.sensorBus.ringCount < 0 || fs.sensorBus.ringCount > 32) {
        throw new Error(`Fighter "${fs.id}" sensorBus ring invalid during importSnapshot`);
      }
    }

    for (let i = 0; i < snapshot.vehicles.length; i++) {
      const vs = snapshot.vehicles[i]!;
      const v = this.vehicles.get(vs.id);
      if (!v) {
        throw new Error(`Vehicle "${vs.id}" not found in SimulationWorld during importSnapshot`);
      }
      if (vs.state.length !== v.state.length) {
        throw new Error(
          `Vehicle "${vs.id}" state length mismatch: expected ${v.state.length}, got ${vs.state.length}`
        );
      }
      if (vs.zohVaneCmds.length !== v.zohVaneCmds.length) {
        throw new Error(`Vehicle "${vs.id}" jet vane count mismatch during importSnapshot`);
      }
      if (vs.autopilot.output.jetVaneCmdsRad.length !== v.autopilot.output.jetVaneCmdsRad.length) {
        throw new Error(`Vehicle "${vs.id}" autopilot jet vane count mismatch during importSnapshot`);
      }
      if (vs.sensorBus.ring.length > 32 || vs.sensorBus.ringCount < 0 || vs.sensorBus.ringCount > 32) {
        throw new Error(`Vehicle "${vs.id}" sensorBus ring invalid during importSnapshot`);
      }
    }

    this.timeSec = snapshot.timeSec;
    this.masterTickCount = snapshot.masterTickCount;
    this.prng.setState(snapshot.prng);

    // 1. 恢复目标实体
    for (let i = 0; i < snapshot.targets.length; i++) {
      const ts = snapshot.targets[i]!;
      const tgt = this.targets.get(ts.id);
      if (!tgt) {
        this.addTarget({
          id: ts.id,
          initialPosNedM: ts.posNedM,
          initialVelNedMS: ts.velNedMS,
          accelNedMS2: ts.accelNedMS2
        });
      } else {
        tgt.posNedM[0] = ts.posNedM[0];
        tgt.posNedM[1] = ts.posNedM[1];
        tgt.posNedM[2] = ts.posNedM[2];
        tgt.velNedMS[0] = ts.velNedMS[0];
        tgt.velNedMS[1] = ts.velNedMS[1];
        tgt.velNedMS[2] = ts.velNedMS[2];
        tgt.accelNedMS2[0] = ts.accelNedMS2[0];
        tgt.accelNedMS2[1] = ts.accelNedMS2[1];
        tgt.accelNedMS2[2] = ts.accelNedMS2[2];
      }
    }

    // 2. 恢复战机实体
    for (let i = 0; i < snapshot.fighters.length; i++) {
      const fs = snapshot.fighters[i]!;
      const f = this.fighters.get(fs.id)!;
      f.state.set(fs.state);
      for (const [storeId, attached] of Object.entries(fs.storesAttached)) {
        f.massModel.setStoreAttached(storeId, attached);
        f.aero.setStoreAttached(storeId, attached);
      }
      f.pilotCommand = { ...fs.pilotCommand };
      f.gearControl = { ...fs.gearControl };
      f.tireStatesZero = !f.gearControl.deployed && this.checkFighterTireStatesZero(f);

      for (let e = 0; e < f.discreteEngines.length; e++) {
        const dst = f.discreteEngines[e]!;
        const src = fs.discreteEngines[e]!;
        dst.throttleCmd = src.throttleCmd;
        dst.afterburnerLit = src.afterburnerLit;
        dst.abIgniteTimerSec = src.abIgniteTimerSec;
        dst.hasFuel = src.hasFuel;
      }
      f.engineGrossThrustsN.set(fs.engineGrossThrustsN);
      f.zohDrydenNoise[0] = fs.zohDrydenNoise[0];
      f.zohDrydenNoise[1] = fs.zohDrydenNoise[1];
      f.zohDrydenNoise[2] = fs.zohDrydenNoise[2];
      for (let u = 0; u < f.zohNozzleCmds.length; u++) {
        f.zohNozzleCmds[u]!.set(fs.zohNozzleCmds[u]!);
      }
      f.zohDeltaECmd = fs.zohDeltaECmd;
      f.zohDeltaACmd = fs.zohDeltaACmd;
      f.zohDeltaRCmd = fs.zohDeltaRCmd;
      f.zohThrottleCmd = fs.zohThrottleCmd;
      f.stepCount = fs.stepCount;
      f.fcsTickCounter = fs.fcsTickCounter;
      f.lastStateTimeSec = fs.lastStateTimeSec ?? snapshot.timeSec;
      f.fcs.importSnapshot(fs.fcs);
      f.sensorBus.importSnapshot(fs.sensorBus);
      f.sensorBus.readLastSampleInPlace(f.sensorSampleScratch);

      // 立即刷新气动账本与起落架接触态（不推进状态与 PRNG），再还原快照中精确比力与角加速度缓存保证后续步逐位一致
      f.k1CacheValid = false;
      this.evaluateFighterDerivative(f.lastStateTimeSec, f.state, f.derivScratch, f);
      f.specificForceBodyMS2[0] = fs.specificForceBodyMS2[0];
      f.specificForceBodyMS2[1] = fs.specificForceBodyMS2[1];
      f.specificForceBodyMS2[2] = fs.specificForceBodyMS2[2];
      f.lastOmegaDotRadS2[0] = fs.lastOmegaDotRadS2[0];
      f.lastOmegaDotRadS2[1] = fs.lastOmegaDotRadS2[1];
      f.lastOmegaDotRadS2[2] = fs.lastOmegaDotRadS2[2];
      f.lastAlphaRad = fs.lastAlphaRad;
      f.lastBetaRad = fs.lastBetaRad;
      f.lastAirspeedMS = fs.lastAirspeedMS;
      f.lastMach = fs.lastMach;
      f.lastDynamicPressurePa = fs.lastDynamicPressurePa;
      f.lastFidelity = fs.lastFidelity;
      f.telemetryDirty = false;
    }

    // 3. 恢复验证弹实体
    for (let i = 0; i < snapshot.vehicles.length; i++) {
      const vs = snapshot.vehicles[i]!;
      const v = this.vehicles.get(vs.id)!;
      v.mounted = vs.mounted;
      v.carrierId = vs.carrierId;
      v.hardpointId = vs.hardpointId;
      v.targetId = vs.targetId;
      v.targetRef = vs.targetId ? (this.targets.get(vs.targetId) ?? null) : null;
      v.carrierRef = vs.carrierId ? (this.fighters.get(vs.carrierId) ?? null) : null;
      v.guidanceMode = vs.guidanceMode;
      v.ignited = vs.ignited;
      v.releaseTimeSec = vs.releaseTimeSec;
      v.ignitionTimeSec = vs.ignitionTimeSec;
      v.guidanceInhibitUntilSec = vs.guidanceInhibitUntilSec;
      v.onRail = vs.onRail;
      v.railDistanceTravelledM = vs.railDistanceTravelledM;
      v.railRelSpeedMS = vs.railRelSpeedMS;
      v.railHardpointPosM[0] = vs.railHardpointPosM[0];
      v.railHardpointPosM[1] = vs.railHardpointPosM[1];
      v.railHardpointPosM[2] = vs.railHardpointPosM[2];
      v.state.set(vs.state);
      v.manualAccelCmd = vs.manualAccelCmd ? { ...vs.manualAccelCmd } : null;
      v.zohDeltaECmd = vs.zohDeltaECmd;
      v.zohDeltaRCmd = vs.zohDeltaRCmd;
      v.zohDeltaACmd = vs.zohDeltaACmd;
      v.zohVaneCmds.set(vs.zohVaneCmds);
      v.zohDrydenNoise[0] = vs.zohDrydenNoise[0];
      v.zohDrydenNoise[1] = vs.zohDrydenNoise[1];
      v.zohDrydenNoise[2] = vs.zohDrydenNoise[2];
      v.prevPosNedM[0] = vs.prevPosNedM[0];
      v.prevPosNedM[1] = vs.prevPosNedM[1];
      v.prevPosNedM[2] = vs.prevPosNedM[2];
      v.prevVelNedMS[0] = vs.prevVelNedMS[0];
      v.prevVelNedMS[1] = vs.prevVelNedMS[1];
      v.prevVelNedMS[2] = vs.prevVelNedMS[2];
      v.prevTgtPosNedM[0] = vs.prevTgtPosNedM[0];
      v.prevTgtPosNedM[1] = vs.prevTgtPosNedM[1];
      v.prevTgtPosNedM[2] = vs.prevTgtPosNedM[2];
      v.prevTgtVelNedMS[0] = vs.prevTgtVelNedMS[0];
      v.prevTgtVelNedMS[1] = vs.prevTgtVelNedMS[1];
      v.prevTgtVelNedMS[2] = vs.prevTgtVelNedMS[2];
      v.stepCount = vs.stepCount;
      v.lastStateTimeSec = snapshot.timeSec;
      v.cpaReached = vs.cpaReached;
      v.bestCpaDistanceM = vs.bestCpaDistanceM === null ? Infinity : vs.bestCpaDistanceM;
      v.lastRangeToTargetM = vs.lastRangeToTargetM === null ? Infinity : vs.lastRangeToTargetM;
      v.prevClosingSpeedMS = vs.prevClosingSpeedMS;
      v.hadClosingApproach = vs.hadClosingApproach;
      v.autopilot.importSnapshot(vs.autopilot);
      v.guidance.importSnapshot(vs.guidance);
      v.tracker.importSnapshot(vs.tracker);
      v.sensorBus.importSnapshot(vs.sensorBus);
      v.sensorBus.readLastSampleInPlace(v.sensorSampleScratch);

      v.k1CacheValid = false;
      if (!v.mounted) {
        this.evaluateVehicleDerivative(v.lastStateTimeSec, v.state, v.derivScratch, v);
      }
      v.specificForceBodyMS2[0] = vs.specificForceBodyMS2[0];
      v.specificForceBodyMS2[1] = vs.specificForceBodyMS2[1];
      v.specificForceBodyMS2[2] = vs.specificForceBodyMS2[2];
      v.lastOmegaDotRadS2[0] = vs.lastOmegaDotRadS2[0];
      v.lastOmegaDotRadS2[1] = vs.lastOmegaDotRadS2[1];
      v.lastOmegaDotRadS2[2] = vs.lastOmegaDotRadS2[2];
      v.rocketRes.thrustN = vs.lastRocketThrustN;
      v.lastMotorBurning = vs.lastMotorBurning;
      v.lastBackPressureDeltaN = vs.lastBackPressureDeltaN;
      v.lastJetVaneForceNormN = vs.lastJetVaneForceNormN;
      v.lastAlphaRad = vs.lastAlphaRad;
      v.lastBetaRad = vs.lastBetaRad;
      v.lastSpeedMS = vs.lastSpeedMS;
      v.lastMach = vs.lastMach;
      v.lastDynamicPressurePa = vs.lastDynamicPressurePa;
      v.telemetryDirty = false;
    }
  }

  public getFighterTelemetry(fighterId: string): FighterTelemetry {
    const f = this.fighters.get(fighterId);
    if (!f) throw new Error(`Fighter "${fighterId}" not found`);
    this.ensureFighterTelemetryFresh(f);
    const mass = f.body.evaluateMass(f.state, f.massSnap);
    quatRotateBodyToNed(f.velNedTmp, f.state, f.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    return {
      id: f.id,
      timeSec: this.timeSec,
      stepCount: f.stepCount,
      posNedM: createVec3(f.state[STATE_IDX_POS]!, f.state[STATE_IDX_POS + 1]!, f.state[STATE_IDX_POS + 2]!),
      velNedMS: createVec3(f.velNedTmp[0]!, f.velNedTmp[1]!, f.velNedTmp[2]!),
      quat: new Float64Array([
        f.state[STATE_IDX_QUAT]!,
        f.state[STATE_IDX_QUAT + 1]!,
        f.state[STATE_IDX_QUAT + 2]!,
        f.state[STATE_IDX_QUAT + 3]!
      ]),
      omegaBodyRadS: createVec3(
        f.state[STATE_IDX_OMEGA]!,
        f.state[STATE_IDX_OMEGA + 1]!,
        f.state[STATE_IDX_OMEGA + 2]!
      ),
      airspeedMS: f.lastAirspeedMS,
      mach: f.lastMach,
      altitudeM: -f.state[STATE_IDX_POS + 2]!,
      alphaRad: f.lastAlphaRad,
      betaRad: f.lastBetaRad,
      dynamicPressurePa: f.lastDynamicPressurePa,
      nzG: -f.specificForceBodyMS2[2]! / G0,
      massKg: mass.totalMassKg,
      activeFidelity: f.lastFidelity,
      deltaERad: f.state[f.surfActOffset]!,
      deltaARad: f.state[f.surfActOffset + 1]!,
      deltaRRad: f.state[f.surfActOffset + 2]!,
      throttle: f.zohThrottleCmd
    };
  }

  public getVehicleTelemetry(vehicleId: string): VehicleTelemetry {
    const v = this.vehicles.get(vehicleId);
    if (!v) throw new Error(`Vehicle "${vehicleId}" not found`);
    if (!v.mounted) {
      this.ensureVehicleTelemetryFresh(v);
    }
    const mass = v.body.evaluateMass(v.state, v.massSnap);
    quatRotateBodyToNed(v.velNedTmp, v.state, v.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    const ay = v.specificForceBodyMS2[1]!;
    const az = v.specificForceBodyMS2[2]!;
    return {
      id: v.id,
      timeSec: this.timeSec,
      stepCount: v.stepCount,
      mounted: v.mounted,
      posNedM: createVec3(v.state[STATE_IDX_POS]!, v.state[STATE_IDX_POS + 1]!, v.state[STATE_IDX_POS + 2]!),
      velNedMS: createVec3(v.velNedTmp[0]!, v.velNedTmp[1]!, v.velNedTmp[2]!),
      quat: new Float64Array([
        v.state[STATE_IDX_QUAT]!,
        v.state[STATE_IDX_QUAT + 1]!,
        v.state[STATE_IDX_QUAT + 2]!,
        v.state[STATE_IDX_QUAT + 3]!
      ]),
      omegaBodyRadS: createVec3(
        v.state[STATE_IDX_OMEGA]!,
        v.state[STATE_IDX_OMEGA + 1]!,
        v.state[STATE_IDX_OMEGA + 2]!
      ),
      speedMS: v.lastSpeedMS,
      mach: v.lastMach,
      altitudeM: -v.state[STATE_IDX_POS + 2]!,
      alphaRad: v.lastAlphaRad,
      betaRad: v.lastBetaRad,
      dynamicPressurePa: v.lastDynamicPressurePa,
      normalAccelG: -az / G0,
      lateralAccelG: Math.hypot(ay, az) / G0,
      motorBurning: v.lastMotorBurning,
      backPressureDeltaN: v.lastBackPressureDeltaN,
      jetVaneForceNormN: v.lastJetVaneForceNormN,
      timeSinceLaunchSec: v.mounted ? 0 : Math.max(0, this.timeSec - v.releaseTimeSec),
      guidanceActive: this.isVehicleGuidanceActive(v.id),
      cpaReached: v.cpaReached,
      bestCpaDistanceM: v.bestCpaDistanceM,
      rangeToTargetM: v.lastRangeToTargetM,
      massKg: mass.totalMassKg
    };
  }

  /**
   * 推进单个 400Hz 主时钟拍：
   * - 目标每主拍推进（400Hz）；
   * - 所有自由飞行验证弹每主拍推进（400Hz）；
   * - 所有战机每 2 主拍推进 1 次（200Hz，接地时自动 N × 200Hz 子步长）。
   */
  public stepMasterTick(): void {
    const dtMaster = this.masterDtSec;
    const tStart = this.timeSec;

    // 1. 记录目标步初位置/速度并推进目标 400Hz（直接引用零 Map 查找）
    for (let i = 0; i < this.vehicleList.length; i++) {
      const veh = this.vehicleList[i]!;
      const tgt = veh.targetRef;
      if (!veh.mounted && tgt) {
        veh.prevTgtPosNedM[0] = tgt.posNedM[0]!;
        veh.prevTgtPosNedM[1] = tgt.posNedM[1]!;
        veh.prevTgtPosNedM[2] = tgt.posNedM[2]!;
        veh.prevTgtVelNedMS[0] = tgt.velNedMS[0]!;
        veh.prevTgtVelNedMS[1] = tgt.velNedMS[1]!;
        veh.prevTgtVelNedMS[2] = tgt.velNedMS[2]!;
      }
    }

    for (let k = 0; k < this.targetList.length; k++) {
      const tgt = this.targetList[k]!;
      for (let i = 0; i < 3; i++) {
        const v0 = tgt.velNedMS[i]!;
        const a = tgt.accelNedMS2[i]!;
        tgt.posNedM[i] = tgt.posNedM[i]! + v0 * dtMaster + 0.5 * a * dtMaster * dtMaster;
        tgt.velNedMS[i] = v0 + a * dtMaster;
      }
    }

    // 2. 推进全部自由飞行验证弹（400Hz）
    for (let i = 0; i < this.vehicleList.length; i++) {
      const veh = this.vehicleList[i]!;
      if (!veh.mounted) {
        this.stepVehicle400Hz(veh, tStart, dtMaster);
      }
    }

    this.masterTickCount++;
    this.timeSec = this.masterTickCount * dtMaster;

    // 3. 战机每 2 主拍推进 1 次（200Hz = 0.005s）
    if (this.masterTickCount % 2 === 0) {
      const dtFighter = dtMaster * 2;
      const tFighterStart = this.timeSec - dtFighter;
      for (let i = 0; i < this.fighterList.length; i++) {
        this.stepFighter200Hz(this.fighterList[i]!, tFighterStart, dtFighter);
      }
    }
  }

  public advanceSeconds(durationSec: number): void {
    const ticks = Math.round(durationSec * this.masterRateHz);
    for (let i = 0; i < ticks; i++) {
      this.stepMasterTick();
    }
  }

  // ==================== 战机 200Hz 耦合步进 ====================

  private readonly fighterLoadsEvaluator: ForceMomentEvaluator<FighterEntity> = (
    _t: number,
    state: Float64Array,
    mass: MassSnapshot,
    f: FighterEntity,
    outLoads: SixDofLoads
  ): void => {
    const altM = -state[STATE_IDX_POS + 2]!;
    const atm = evaluateISA1976(altM, f.atm);

    const u = state[STATE_IDX_VEL]!;
    const v = state[STATE_IDX_VEL + 1]!;
    const w = state[STATE_IDX_VEL + 2]!;
    const rawV = Math.sqrt(u * u + v * v + w * w);

    // 叠加连续 Dryden 湍流阵风（未开启时跳过计算）
    let ua = u;
    let va = v;
    let wa = w;
    let airspeed = rawV;
    if (this.drydenConfig.enabled) {
      evaluateDrydenGustBody(f.gustBodyTmp, state, rawV, this.drydenConfig, 0, f.drydenOffset);
      ua = u - f.gustBodyTmp[0]!;
      va = v - f.gustBodyTmp[1]!;
      wa = w - f.gustBodyTmp[2]!;
      airspeed = Math.sqrt(ua * ua + va * va + wa * wa);
    }
    const alpha = Math.atan2(wa, Math.max(Math.abs(ua), 1e-6) * (ua >= 0 ? 1 : -1));
    const beta = Math.asin(clampValue(va / Math.max(airspeed, 1e-6), -1, 1));
    const mach = airspeed / atm.speedOfSoundMS;

    f.aeroIn.airspeedMS = airspeed;
    f.aeroIn.alphaRad = alpha;
    f.aeroIn.betaRad = beta;
    f.aeroIn.alphaDotRadS = 0;
    f.aeroIn.mach = mach;
    f.aeroIn.densityKgM3 = atm.densityKgM3;
    f.aeroIn.altitudeAglM = Math.max(0, f.gear.config.groundNedZM - state[STATE_IDX_POS + 2]!);
    f.aeroIn.pRadS = state[STATE_IDX_OMEGA]!;
    f.aeroIn.qRadS = state[STATE_IDX_OMEGA + 1]!;
    f.aeroIn.rRadS = state[STATE_IDX_OMEGA + 2]!;
    f.aeroIn.deltaERad = state[f.surfActOffset]!;
    f.aeroIn.deltaARad = state[f.surfActOffset + 1]!;
    f.aeroIn.deltaRRad = state[f.surfActOffset + 2]!;
    f.aeroIn.powerOn = true;
    f.aeroIn.cgM[0] = mass.cgM[0]!;
    f.aeroIn.cgM[1] = mass.cgM[1]!;
    f.aeroIn.cgM[2] = mass.cgM[2]!;

    f.aero.evaluate(f.aeroIn, f.ledger);
    vec3Add(outLoads.forceBodyN, outLoads.forceBodyN, f.ledger.forceBodyN);
    vec3Add(outLoads.momentCgNm, outLoads.momentCgNm, f.ledger.momentCgNm);

    // 涡扇推进 + 通用多轴铰接矢量喷口（零堆分配）
    f.airVelBodyTmp[0] = ua;
    f.airVelBodyTmp[1] = va;
    f.airVelBodyTmp[2] = wa;

    let nozzleOffset = f.nozzleActOffset;
    let totalFuelFlowKgS = 0;
    const tfIn = f.tfEvalIn;
    tfIn.mach = mach;
    tfIn.altitudeM = altM;
    tfIn.airDensityKgM3 = atm.densityKgM3;
    tfIn.airspeedBodyMS = f.airVelBodyTmp;
    tfIn.cgM = mass.cgM;

    for (let i = 0; i < f.units.length; i++) {
      const unit = f.units[i]!;
      const view = f.nozzleDeflViews[i]!;
      for (let j = 0; j < view.length; j++) {
        view[j] = state[nozzleOffset + j]!;
      }
      nozzleOffset += view.length;

      tfIn.spoolState = clampValue(state[f.spoolOffset + i]!, 0, 1);
      tfIn.discrete = f.discreteEngines[i]!;
      unit.engine.evaluateWithNozzleInPlace(
        tfIn,
        unit.nozzle,
        view,
        f.tfScratch,
        f.propOut
      );
      f.engineGrossThrustsN[i] = f.tfScratch.grossThrustN;
      totalFuelFlowKgS += f.propOut.fuelFlowKgS;
      accumulatePropulsionToSixDofLoads(f.propOut, outLoads);
    }

    // 燃油按各油箱均匀/比例消耗（防止单箱偏置破坏配平）
    const nTanks = f.massModel.variableMassCount;
    if (nTanks > 0 && totalFuelFlowKgS > 0) {
      const perTank = totalFuelFlowKgS / nTanks;
      for (let i = 0; i < nTanks; i++) {
        outLoads.commandedBurnRatesKgS[i] = perTank;
      }
    }

    // 起落架（未禁用接地，且处于展开态或仍有未衰减完的轮胎态时才评估；收起且全零态跳过与原衰减方程逐位等价）
    if (!this.disableGroundContact && (f.gearControl.deployed || !f.tireStatesZero)) {
      f.gear.evaluateInPlace(
        state,
        mass,
        f.tireOffset,
        f.gearControl,
        f.gearOut,
        f.outDerivRef,
        f.tireOffset
      );
      accumulateGearToSixDofLoads(f.gearOut, outLoads);
    } else if (f.gearOut.contactCount !== 0) {
      f.gearOut.contactCount = 0;
    }

    // 记录非重力比力 F_total / m 与遥测缓存
    const invM = 1 / mass.totalMassKg;
    f.specificForceBodyMS2[0] = outLoads.forceBodyN[0]! * invM;
    f.specificForceBodyMS2[1] = outLoads.forceBodyN[1]! * invM;
    f.specificForceBodyMS2[2] = outLoads.forceBodyN[2]! * invM;
    f.lastAlphaRad = alpha;
    f.lastBetaRad = beta;
    f.lastAirspeedMS = airspeed;
    f.lastMach = mach;
    f.lastDynamicPressurePa = f.ledger.dynamicPressurePa;
    f.lastFidelity = f.ledger.activeFidelity;
  };

  private readonly evaluateFighterDerivative = (
    t: number,
    state: Float64Array,
    outDeriv: Float64Array,
    f: FighterEntity
  ): void => {
    outDeriv.fill(0);
    if (
      f.k1CacheValid &&
      state === f.state &&
      t === f.k1CacheTimeSec &&
      (f.sixDofOptions.stepDtSec ?? 0) === f.k1CacheStepDtSec
    ) {
      // 复用刚完成的步初 6-DOF + 气动 + 推进 + 起落架导数切片（逐位等价），避免 RK4 k1 重复全量求值
      f.k1CacheValid = false;
      const bodyAndTireDim = f.spoolOffset;
      const cached = f.derivScratch;
      for (let i = 0; i < bodyAndTireDim; i++) {
        outDeriv[i] = cached[i]!;
      }
    } else {
      f.outDerivRef = outDeriv;
      f.body.computeDerivative(t, state, outDeriv, f.sixDofOptions);
      f.lastOmegaDotRadS2[0] = outDeriv[STATE_IDX_OMEGA]!;
      f.lastOmegaDotRadS2[1] = outDeriv[STATE_IDX_OMEGA + 1]!;
      f.lastOmegaDotRadS2[2] = outDeriv[STATE_IDX_OMEGA + 2]!;
    }

    // 涡扇连续 Spool 导数
    for (let i = 0; i < f.units.length; i++) {
      outDeriv[f.spoolOffset + i] = f.units[i]!.engine.computeSpoolDerivative(
        state[f.spoolOffset + i]!,
        f.discreteEngines[i]!
      );
    }

    // 连续气动舵面一阶作动器导数
    outDeriv[f.surfActOffset] = evaluateContinuousActuatorDerivative(
      state[f.surfActOffset]!,
      f.zohDeltaECmd,
      f.surfSpecs[0]
    );
    outDeriv[f.surfActOffset + 1] = evaluateContinuousActuatorDerivative(
      state[f.surfActOffset + 1]!,
      f.zohDeltaACmd,
      f.surfSpecs[1]
    );
    outDeriv[f.surfActOffset + 2] = evaluateContinuousActuatorDerivative(
      state[f.surfActOffset + 2]!,
      f.zohDeltaRCmd,
      f.surfSpecs[2]
    );

    // 连续矢量喷口一阶作动器导数
    let axIdx = 0;
    for (let uIdx = 0; uIdx < f.units.length; uIdx++) {
      const cmdArr = f.zohNozzleCmds[uIdx]!;
      for (let j = 0; j < cmdArr.length; j++) {
        if (f.nozzleContinuousFlags[axIdx]) {
          outDeriv[f.nozzleActOffset + axIdx] = evaluateContinuousActuatorDerivative(
            state[f.nozzleActOffset + axIdx]!,
            cmdArr[j]!,
            f.nozzleSpecs[axIdx]!
          );
        }
        axIdx++;
      }
    }

    // Dryden 5 态连续滤波导数（未启用时导数恒为 0，直接跳过）
    if (this.drydenConfig.enabled) {
      evaluateDrydenDerivative(
        outDeriv,
        state,
        f.zohDrydenNoise,
        f.lastAirspeedMS,
        this.drydenConfig,
        f.drydenOffset,
        f.drydenOffset,
        0
      );
    }
  };

  private readonly postStepFighter = (
    _tNext: number,
    state: Float64Array,
    _dt: number,
    f: FighterEntity
  ): void => {
    quatNormalize(state, state, STATE_IDX_QUAT, STATE_IDX_QUAT);
    const nVar = f.massModel.variableMassCount;
    for (let i = 0; i < nVar; i++) {
      if (state[STATE_IDX_VAR_MASS + i]! < 0) state[STATE_IDX_VAR_MASS + i] = 0;
    }
    if (!this.disableGroundContact && (f.gearControl.deployed || !f.tireStatesZero)) {
      f.gear.postStepProject(state, f.tireOffset);
      if (!f.gearControl.deployed) {
        f.tireStatesZero = this.checkFighterTireStatesZero(f);
      }
    }
    for (let i = 0; i < f.units.length; i++) {
      state[f.spoolOffset + i] = clampValue(state[f.spoolOffset + i]!, 0, 1);
    }
    // 步末作动器位置限幅投影
    state[f.surfActOffset] = projectActuatorPosition(state[f.surfActOffset]!, f.surfSpecs[0]);
    state[f.surfActOffset + 1] = projectActuatorPosition(state[f.surfActOffset + 1]!, f.surfSpecs[1]);
    state[f.surfActOffset + 2] = projectActuatorPosition(state[f.surfActOffset + 2]!, f.surfSpecs[2]);

    for (let k = 0; k < f.totalNozzleAxes; k++) {
      state[f.nozzleActOffset + k] = projectActuatorPosition(
        state[f.nozzleActOffset + k]!,
        f.nozzleSpecs[k]!
      );
    }
  };

  private stepFighter200Hz(f: FighterEntity, tStart: number, dtBase: number): void {
    // 1. 离散 100Hz 传感器总线采样与飞控更新（每 2 个 200Hz 步执行 1 次并 ZOH，零堆分配）
    let cachedMass: MassSnapshot | null = null;
    if (f.fcsTickCounter % 2 === 0) {
      this.ensureFighterTelemetryFresh(f);
      const mass = f.body.evaluateMass(f.state, f.massSnap);
      cachedMass = mass;
      quatRotateBodyToNed(f.velNedTmp, f.state, f.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

      const sIn = f.sensorInputScratch;
      sIn.timeSec = tStart;
      sIn.cgM = mass.cgM;
      sIn.airspeedMS = f.lastAirspeedMS;
      sIn.alphaRad = f.lastAlphaRad;
      sIn.betaRad = f.lastBetaRad;
      sIn.mach = f.lastMach;
      sIn.altitudeM = -f.state[STATE_IDX_POS + 2]!;
      sIn.dynamicPressurePa = f.lastDynamicPressurePa;
      const sample = f.sensorBus.sampleInPlace(sIn, f.sensorSampleScratch);

      if (f.enableFcs) {
        f.inertiaDiagTmp[0] = mass.inertia[0]!;
        f.inertiaDiagTmp[1] = mass.inertia[4]!;
        f.inertiaDiagTmp[2] = mass.inertia[8]!;

        const fcsIn = f.fcsInputScratch;
        fcsIn.dtSec = dtBase * 2;
        fcsIn.pilot = f.pilotCommand;
        fcsIn.airspeedMS = sample.airspeedMS;
        fcsIn.alphaRad = sample.alphaRad;
        fcsIn.betaRad = sample.betaRad;
        fcsIn.mach = sample.mach;
        fcsIn.dynamicPressurePa = sample.dynamicPressurePa;
        fcsIn.nzG = f.useEccentricImu ? sample.imuNzG : sample.nzG;
        fcsIn.omegaBodyRadS = sample.omegaBodyRadS;
        fcsIn.quat = sample.quat;
        fcsIn.cgM = mass.cgM;
        fcsIn.inertiaDiagKgM2 = f.inertiaDiagTmp;
        fcsIn.engineGrossThrustsN = f.engineGrossThrustsN;

        const baselineOut = f.fcs.step(fcsIn);
        let activeOut: FighterFcsOutput = baselineOut;
        if (f.customFcsHook) {
          const customOut = f.customFcsOutScratch;
          customOut.deltaECmdRad = baselineOut.deltaECmdRad;
          customOut.deltaACmdRad = baselineOut.deltaACmdRad;
          customOut.deltaRCmdRad = baselineOut.deltaRCmdRad;
          customOut.throttleCmd = baselineOut.throttleCmd;
          for (let i = 0; i < baselineOut.nozzleAngleCmdsRad.length; i++) {
            customOut.nozzleAngleCmdsRad[i]!.set(baselineOut.nozzleAngleCmdsRad[i]!);
          }
          f.customFcsHook(fcsIn, baselineOut, customOut);
          // 强制输出限幅与 NaN/Infinity 保护
          customOut.deltaECmdRad = Number.isFinite(customOut.deltaECmdRad)
            ? clampValue(customOut.deltaECmdRad, f.surfSpecs[0].minPos, f.surfSpecs[0].maxPos)
            : baselineOut.deltaECmdRad;
          customOut.deltaACmdRad = Number.isFinite(customOut.deltaACmdRad)
            ? clampValue(customOut.deltaACmdRad, f.surfSpecs[1].minPos, f.surfSpecs[1].maxPos)
            : baselineOut.deltaACmdRad;
          customOut.deltaRCmdRad = Number.isFinite(customOut.deltaRCmdRad)
            ? clampValue(customOut.deltaRCmdRad, f.surfSpecs[2].minPos, f.surfSpecs[2].maxPos)
            : baselineOut.deltaRCmdRad;
          customOut.throttleCmd = Number.isFinite(customOut.throttleCmd)
            ? clampValue(customOut.throttleCmd, 0, 1)
            : baselineOut.throttleCmd;
          let axIdx = 0;
          for (let uIdx = 0; uIdx < customOut.nozzleAngleCmdsRad.length; uIdx++) {
            const arr = customOut.nozzleAngleCmdsRad[uIdx]!;
            const baseArr = baselineOut.nozzleAngleCmdsRad[uIdx]!;
            for (let j = 0; j < arr.length; j++) {
              const sp = f.nozzleSpecs[axIdx]!;
              arr[j] = Number.isFinite(arr[j]!)
                ? clampValue(arr[j]!, sp.minPos, sp.maxPos)
                : baseArr[j]!;
              axIdx++;
            }
          }
          activeOut = customOut;
        }
        f.zohDeltaECmd = activeOut.deltaECmdRad;
        f.zohDeltaACmd = activeOut.deltaACmdRad;
        f.zohDeltaRCmd = activeOut.deltaRCmdRad;
        f.zohThrottleCmd = activeOut.throttleCmd;
        for (let i = 0; i < activeOut.nozzleAngleCmdsRad.length; i++) {
          f.zohNozzleCmds[i]!.set(activeOut.nozzleAngleCmdsRad[i]!);
        }
      } else {
        f.zohThrottleCmd = f.pilotCommand.throttle;
      }
    } else if (!f.enableFcs) {
      f.zohThrottleCmd = f.pilotCommand.throttle;
    }
    f.fcsTickCounter++;

    // 2. 步边界离散更新：加力点火事件、Dryden ZOH 白噪声与非连续喷口（若有）
    let totalFuelLeft = 0;
    for (let k = 0; k < f.massModel.variableMassCount; k++) {
      totalFuelLeft += f.state[STATE_IDX_VAR_MASS + k]!;
    }
    const hasFuel = totalFuelLeft > 1e-3;
    for (let i = 0; i < f.units.length; i++) {
      const ds = f.discreteEngines[i]!;
      const prevThrottle = ds.throttleCmd;
      const prevAb = ds.afterburnerLit;
      const prevFuel = ds.hasFuel;
      f.units[i]!.engine.updateDiscreteState(
        ds,
        f.zohThrottleCmd,
        f.state[f.spoolOffset + i]!,
        dtBase,
        hasFuel
      );
      if (ds.throttleCmd !== prevThrottle || ds.afterburnerLit !== prevAb || ds.hasFuel !== prevFuel) {
        f.k1CacheValid = false;
      }
    }

    sampleDrydenNoiseZOH(f.zohDrydenNoise, this.prng, dtBase, this.drydenConfig.enabled);

    // 3. 接地子步判定（固定 N × 200Hz 耦合积分，步内 ZOH；起落架收起时跳过多余 evaluateMass）
    let nSub = 1;
    if (!this.disableGroundContact && f.gearControl.deployed) {
      const mass = cachedMass ?? f.body.evaluateMass(f.state, f.massSnap);
      if (f.gear.shouldUseContactSubsteps(f.state, mass, dtBase, true)) {
        nSub = f.gear.substepsOnContact;
      }
    }
    const dtSub = dtBase / nSub;
    f.sixDofOptions.stepDtSec = dtSub;
    let tCur = tStart;
    for (let s = 0; s < nSub; s++) {
      tCur = f.rk4.step(tCur, dtSub, f.state, this.evaluateFighterDerivative, f, this.postStepFighter);
    }

    // 任何不满足连续刚性门禁的喷口轴在步边界用解析指数更新
    let axIdx = 0;
    for (let uIdx = 0; uIdx < f.units.length; uIdx++) {
      const cmdArr = f.zohNozzleCmds[uIdx]!;
      for (let j = 0; j < cmdArr.length; j++) {
        if (!f.nozzleContinuousFlags[axIdx]) {
          f.state[f.nozzleActOffset + axIdx] = stepExactDiscreteActuator(
            f.state[f.nozzleActOffset + axIdx]!,
            cmdArr[j]!,
            dtBase,
            f.nozzleSpecs[axIdx]!
          );
        }
        axIdx++;
      }
    }

    // 惰性标记步末遥测脏位：仅在下次 100Hz 传感器采样或外部视图/快照读取时刷新，省去奇数拍多余第 5 次全量导数求值
    f.lastStateTimeSec = tStart + dtBase;
    f.telemetryDirty = true;
    f.k1CacheValid = false;
    f.stepCount++;
  }

  // ==================== 验证弹 400Hz 步进 ====================

  private readonly vehicleLoadsEvaluator: ForceMomentEvaluator<VehicleEntity> = (
    t: number,
    state: Float64Array,
    mass: MassSnapshot,
    v: VehicleEntity,
    outLoads: SixDofLoads
  ): void => {
    const altM = -state[STATE_IDX_POS + 2]!;
    const atm = evaluateISA1976(altM, v.atm);

    const u = state[STATE_IDX_VEL]!;
    const vv = state[STATE_IDX_VEL + 1]!;
    const w = state[STATE_IDX_VEL + 2]!;
    const rawV = Math.sqrt(u * u + vv * vv + w * w);

    // 连续 Dryden 阵风叠加（未开启时跳过）
    let ua = u;
    let va = vv;
    let wa = w;
    let airspeed = rawV;
    if (this.drydenConfig.enabled) {
      evaluateDrydenGustBody(v.gustBodyTmp, state, rawV, this.drydenConfig, 0, v.drydenOffset);
      ua = u - v.gustBodyTmp[0]!;
      va = vv - v.gustBodyTmp[1]!;
      wa = w - v.gustBodyTmp[2]!;
      airspeed = Math.sqrt(ua * ua + va * va + wa * wa);
    }
    const alpha = Math.atan2(wa, Math.max(Math.abs(ua), 1e-6) * (ua >= 0 ? 1 : -1));
    const beta = Math.asin(clampValue(va / Math.max(airspeed, 1e-6), -1, 1));
    const mach = airspeed / atm.speedOfSoundMS;

    // 1. 固体火箭推进评估（含背压 T(h) 与熄火严格清零，零堆分配）
    const burnElapsed = v.ignited ? Math.max(0, t - v.ignitionTimeSec) : 0;
    const remProp = state[STATE_IDX_VAR_MASS]!;
    v.rocketEvalIn.ignited = v.ignited;
    v.rocketEvalIn.burnElapsedSec = burnElapsed;
    v.rocketEvalIn.remainingPropellantKg = remProp;
    v.rocketEvalIn.ambientPressurePa = atm.pressurePa;
    v.rocketEvalIn.cgM = mass.cgM;
    v.motor.evaluateInPlace(v.rocketEvalIn, v.rocketRes);

    // 2. 气动评估（严格区分 powerOn / powerOff 底阻曲线）
    v.aeroIn.airspeedMS = airspeed;
    v.aeroIn.alphaRad = alpha;
    v.aeroIn.betaRad = beta;
    v.aeroIn.alphaDotRadS = 0;
    v.aeroIn.mach = mach;
    v.aeroIn.densityKgM3 = atm.densityKgM3;
    v.aeroIn.altitudeAglM = Math.max(0, altM);
    v.aeroIn.pRadS = state[STATE_IDX_OMEGA]!;
    v.aeroIn.qRadS = state[STATE_IDX_OMEGA + 1]!;
    v.aeroIn.rRadS = state[STATE_IDX_OMEGA + 2]!;
    v.aeroIn.deltaERad = state[v.finActOffset]!;
    v.aeroIn.deltaRRad = state[v.finActOffset + 1]!;
    v.aeroIn.deltaARad = state[v.finActOffset + 2]!;
    v.aeroIn.powerOn = v.rocketRes.isBurning;
    v.aeroIn.cgM[0] = mass.cgM[0]!;
    v.aeroIn.cgM[1] = mass.cgM[1]!;
    v.aeroIn.cgM[2] = mass.cgM[2]!;

    v.aero.evaluate(v.aeroIn, v.ledger);
    vec3Add(outLoads.forceBodyN, outLoads.forceBodyN, v.ledger.forceBodyN);
    vec3Add(outLoads.momentCgNm, outLoads.momentCgNm, v.ledger.momentCgNm);

    // 3. 推进与可选燃气舵（熄火瞬间燃气舵侧力严格清零）
    let vaneForceNorm = 0;
    if (v.jetVanes && v.vaneEval) {
      for (let i = 0; i < v.vaneCount; i++) {
        v.vaneDeflTmp[i] = state[v.vaneActOffset + i]!;
      }
      v.jetVanes.writeCombinedRocketOutput(
        v.rocketRes,
        v.vaneDeflTmp,
        mass.cgM,
        v.vaneEval,
        v.propOut
      );
      vaneForceNorm = vec3Norm(v.vaneEval.vaneSideForceBodyN);
    } else {
      v.motor.writeToPropulsionOutput(v.rocketRes, v.propOut);
    }

    accumulatePropulsionToSixDofLoads(v.propOut, outLoads);
    if (v.massModel.variableMassCount > 0) {
      outLoads.commandedBurnRatesKgS[0] = v.propOut.fuelFlowKgS;
    }

    // 4. 记录真实非重力比力 F_total / m 与遥测缓存
    const invM = 1 / mass.totalMassKg;
    v.specificForceBodyMS2[0] = outLoads.forceBodyN[0]! * invM;
    v.specificForceBodyMS2[1] = outLoads.forceBodyN[1]! * invM;
    v.specificForceBodyMS2[2] = outLoads.forceBodyN[2]! * invM;
    v.lastMotorBurning = v.rocketRes.isBurning;
    v.lastBackPressureDeltaN = v.rocketRes.backPressureDeltaN;
    v.lastJetVaneForceNormN = vaneForceNorm;
    v.lastAlphaRad = alpha;
    v.lastBetaRad = beta;
    v.lastSpeedMS = airspeed;
    v.lastMach = mach;
    v.lastDynamicPressurePa = v.ledger.dynamicPressurePa;
  };

  private readonly evaluateVehicleDerivative = (
    t: number,
    state: Float64Array,
    outDeriv: Float64Array,
    v: VehicleEntity
  ): void => {
    outDeriv.fill(0);
    if (
      v.k1CacheValid &&
      state === v.state &&
      t === v.k1CacheTimeSec &&
      (v.sixDofOptions.stepDtSec ?? 0) === v.k1CacheStepDtSec
    ) {
      // 复用刚完成的步初 6-DOF + 气动 + 固推 + 燃气舵导数切片（逐位等价），消除 RK4 k1 重复全量求值
      v.k1CacheValid = false;
      const bodyDim = v.body.stateDim;
      const cached = v.derivScratch;
      for (let i = 0; i < bodyDim; i++) {
        outDeriv[i] = cached[i]!;
      }
    } else {
      v.outDerivRef = outDeriv;
      v.body.computeDerivative(t, state, outDeriv, v.sixDofOptions);
      v.lastOmegaDotRadS2[0] = outDeriv[STATE_IDX_OMEGA]!;
      v.lastOmegaDotRadS2[1] = outDeriv[STATE_IDX_OMEGA + 1]!;
      v.lastOmegaDotRadS2[2] = outDeriv[STATE_IDX_OMEGA + 2]!;
    }

    // 尾翼连续一阶作动器导数
    if (v.finContinuousFlags[0]) {
      outDeriv[v.finActOffset] = evaluateContinuousActuatorDerivative(
        state[v.finActOffset]!,
        v.zohDeltaECmd,
        v.finSpecs[0]
      );
    }
    if (v.finContinuousFlags[1]) {
      outDeriv[v.finActOffset + 1] = evaluateContinuousActuatorDerivative(
        state[v.finActOffset + 1]!,
        v.zohDeltaRCmd,
        v.finSpecs[1]
      );
    }
    if (v.finContinuousFlags[2]) {
      outDeriv[v.finActOffset + 2] = evaluateContinuousActuatorDerivative(
        state[v.finActOffset + 2]!,
        v.zohDeltaACmd,
        v.finSpecs[2]
      );
    }

    // 燃气舵连续一阶作动器导数
    for (let i = 0; i < v.vaneCount; i++) {
      if (v.vaneContinuousFlags[i]) {
        outDeriv[v.vaneActOffset + i] = evaluateContinuousActuatorDerivative(
          state[v.vaneActOffset + i]!,
          v.zohVaneCmds[i]!,
          v.vaneSpecs[i]!
        );
      }
    }

    // Dryden 5 态连续滤波导数（未启用时跳过）
    if (this.drydenConfig.enabled) {
      evaluateDrydenDerivative(
        outDeriv,
        state,
        v.zohDrydenNoise,
        v.lastSpeedMS,
        this.drydenConfig,
        v.drydenOffset,
        v.drydenOffset,
        0
      );
    }
  };

  private readonly postStepVehicle = (
    _tNext: number,
    state: Float64Array,
    _dt: number,
    v: VehicleEntity
  ): void => {
    quatNormalize(state, state, STATE_IDX_QUAT, STATE_IDX_QUAT);
    if (state[STATE_IDX_VAR_MASS]! < 0) state[STATE_IDX_VAR_MASS] = 0;
    state[v.finActOffset] = projectActuatorPosition(state[v.finActOffset]!, v.finSpecs[0]);
    state[v.finActOffset + 1] = projectActuatorPosition(state[v.finActOffset + 1]!, v.finSpecs[1]);
    state[v.finActOffset + 2] = projectActuatorPosition(state[v.finActOffset + 2]!, v.finSpecs[2]);
    for (let i = 0; i < v.vaneCount; i++) {
      state[v.vaneActOffset + i] = projectActuatorPosition(
        state[v.vaneActOffset + i]!,
        v.vaneSpecs[i]!
      );
    }
  };

  private stepVehicle400Hz(v: VehicleEntity, tStart: number, dt: number): void {
    // 保存步初 NED 位置/速度用于精确三次 Hermite CPA 计算
    v.prevPosNedM[0] = v.state[STATE_IDX_POS]!;
    v.prevPosNedM[1] = v.state[STATE_IDX_POS + 1]!;
    v.prevPosNedM[2] = v.state[STATE_IDX_POS + 2]!;
    quatRotateBodyToNed(v.prevVelNedMS, v.state, v.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

    // 1. 每 2 主拍（200Hz = 0.005s）离散通过 SensorBus 采样并更新制导与三回路自驾，步内严格 ZOH（零堆分配）
    if (v.stepCount % 2 === 0) {
      this.ensureVehicleTelemetryFresh(v);
      const mass = v.body.evaluateMass(v.state, v.massSnap);
      v.inertiaDiagTmp[0] = mass.inertia[0]!;
      v.inertiaDiagTmp[1] = mass.inertia[4]!;
      v.inertiaDiagTmp[2] = mass.inertia[8]!;

      const sIn = v.sensorInputScratch;
      sIn.timeSec = tStart;
      sIn.cgM = mass.cgM;
      sIn.airspeedMS = v.lastSpeedMS;
      sIn.alphaRad = v.lastAlphaRad;
      sIn.betaRad = v.lastBetaRad;
      sIn.mach = v.lastMach;
      sIn.altitudeM = -v.state[STATE_IDX_POS + 2]!;
      sIn.dynamicPressurePa = v.lastDynamicPressurePa;
      const sample = v.sensorBus.sampleInPlace(sIn, v.sensorSampleScratch);

      let accelCmd: VehicleAutopilotAccelCommand;
      const tgt = v.targetRef;
      if (v.manualAccelCmd) {
        accelCmd = v.manualAccelCmd;
      } else if (tgt) {
        const meas = v.tracker.measureInPlace(
          sample.posNedM,
          sample.velNedMS,
          sample.quat,
          tgt.posNedM,
          tgt.velNedMS,
          tStart,
          this.prng,
          v.trackerMeasScratch
        );
        const gIn = v.guidanceInputScratch;
        gIn.timeSinceLaunchSec = Math.max(0, tStart - v.releaseTimeSec);
        gIn.guidanceActive = tStart >= v.guidanceInhibitUntilSec - 1e-12;
        gIn.selfPosNedM = sample.posNedM;
        gIn.selfVelNedMS = sample.velNedMS;
        gIn.selfQuat = sample.quat;
        gIn.tracker = meas;
        gIn.targetAccelEstNedMS2 = tgt.accelNedMS2;
        accelCmd = v.guidance.computeInPlace(gIn);
      } else {
        accelCmd = v.zeroAccelCmd;
      }

      const apIn = v.apInputScratch;
      apIn.dtSec = dt * 2;
      apIn.command = accelCmd;
      apIn.accelBodyMS2 = v.useEccentricImu ? sample.imuAccelBodyMS2 : sample.accelCgBodyMS2;
      apIn.omegaBodyRadS = sample.omegaBodyRadS;
      apIn.airspeedMS = sample.airspeedMS;
      apIn.mach = sample.mach;
      apIn.dynamicPressurePa = sample.dynamicPressurePa;
      apIn.massKg = mass.totalMassKg;
      apIn.inertiaDiagKgM2 = v.inertiaDiagTmp;
      apIn.cgXM = mass.cgM[0]!;
      apIn.cgM = mass.cgM;
      apIn.rocketThrustN = v.rocketRes.thrustN;

      const apOut = v.autopilot.step(apIn);

      v.zohDeltaECmd = apOut.deltaECmdRad;
      v.zohDeltaRCmd = apOut.deltaRCmdRad;
      v.zohDeltaACmd = apOut.deltaACmdRad;
      v.zohVaneCmds.set(apOut.jetVaneCmdsRad);
    }

    // 2. 步边界 Dryden ZOH 白噪声采样
    sampleDrydenNoiseZOH(v.zohDrydenNoise, this.prng, dt, this.drydenConfig.enabled);

    // 3. 400Hz RK4 积分
    v.sixDofOptions.stepDtSec = dt;
    v.rk4.step(tStart, dt, v.state, this.evaluateVehicleDerivative, v, this.postStepVehicle);

    // 滑轨约束阶段：按发射体相对载机挂点的真实轴向速度与位移精确积分滑轨行程，并施加离轨前滑轨姿态/角速率/横向约束
    const railLengthM = v.vehicleAsset.launchDynamics.railLengthM;
    if (v.onRail && railLengthM > 0) {
      const carrier = v.carrierRef;
      if (carrier) {
        const carrierMass = carrier.body.evaluateMass(carrier.state, carrier.massSnap);
        vec3Sub(v.railArmTmp, v.railHardpointPosM, carrierMass.cgM);
        vec3Cross(v.railOmegaCrossTmp, carrier.state, v.railArmTmp, 0, STATE_IDX_OMEGA, 0);
        v.railPylonVelBodyTmp[0] = carrier.state[STATE_IDX_VEL]! + v.railOmegaCrossTmp[0]!;
        v.railPylonVelBodyTmp[1] = carrier.state[STATE_IDX_VEL + 1]! + v.railOmegaCrossTmp[1]!;
        v.railPylonVelBodyTmp[2] = carrier.state[STATE_IDX_VEL + 2]! + v.railOmegaCrossTmp[2]!;

        quatRotateBodyToNed(v.railPylonVelNedTmp, carrier.state, v.railPylonVelBodyTmp, 0, STATE_IDX_QUAT, 0);
        quatRotateBodyToNed(v.railFwdNedTmp, carrier.state, v.railFwdAxisBodyTmp, 0, STATE_IDX_QUAT, 0);
        quatRotateBodyToNed(v.velNedTmp, v.state, v.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

        vec3Sub(v.railRelVelNedTmp, v.velNedTmp, v.railPylonVelNedTmp);
        const vRelAxial = Math.max(0, vec3Dot(v.railRelVelNedTmp, v.railFwdNedTmp));
        v.railDistanceTravelledM += 0.5 * (v.railRelSpeedMS + vRelAxial) * dt;
        v.railRelSpeedMS = vRelAxial;

        if (v.railDistanceTravelledM < railLengthM) {
          // 滑轨鞋机械约束：离轨前保持与载机滑轨同姿态、同角速率，并将世界位置精确投影到滑轨直线上
          // （按 dtCarrierLead 对齐 400Hz 弹体与 200Hz 载机之间的半步时间差，消除锯齿漂移）
          quatRotateBodyToNed(v.railArmNedTmp, carrier.state, v.railArmTmp, 0, STATE_IDX_QUAT, 0);
          const dtCarrierLead = Math.max(0, tStart + dt - carrier.lastStateTimeSec);
          const sRail = v.railDistanceTravelledM;
          v.state[STATE_IDX_POS] =
            carrier.state[STATE_IDX_POS]! +
            v.railArmNedTmp[0]! +
            v.railPylonVelNedTmp[0]! * dtCarrierLead +
            v.railFwdNedTmp[0]! * sRail;
          v.state[STATE_IDX_POS + 1] =
            carrier.state[STATE_IDX_POS + 1]! +
            v.railArmNedTmp[1]! +
            v.railPylonVelNedTmp[1]! * dtCarrierLead +
            v.railFwdNedTmp[1]! * sRail;
          v.state[STATE_IDX_POS + 2] =
            carrier.state[STATE_IDX_POS + 2]! +
            v.railArmNedTmp[2]! +
            v.railPylonVelNedTmp[2]! * dtCarrierLead +
            v.railFwdNedTmp[2]! * sRail;

          v.state[STATE_IDX_QUAT] = carrier.state[STATE_IDX_QUAT]!;
          v.state[STATE_IDX_QUAT + 1] = carrier.state[STATE_IDX_QUAT + 1]!;
          v.state[STATE_IDX_QUAT + 2] = carrier.state[STATE_IDX_QUAT + 2]!;
          v.state[STATE_IDX_QUAT + 3] = carrier.state[STATE_IDX_QUAT + 3]!;
          quatNormalize(v.state, v.state, STATE_IDX_QUAT, STATE_IDX_QUAT);

          v.state[STATE_IDX_OMEGA] = carrier.state[STATE_IDX_OMEGA]!;
          v.state[STATE_IDX_OMEGA + 1] = carrier.state[STATE_IDX_OMEGA + 1]!;
          v.state[STATE_IDX_OMEGA + 2] = carrier.state[STATE_IDX_OMEGA + 2]!;

          v.state[STATE_IDX_VEL] = v.railPylonVelBodyTmp[0]! + vRelAxial;
          v.state[STATE_IDX_VEL + 1] = v.railPylonVelBodyTmp[1]!;
          v.state[STATE_IDX_VEL + 2] = v.railPylonVelBodyTmp[2]!;
        } else {
          v.onRail = false;
        }
      } else {
        this.evaluateVehicleDerivative(tStart + dt, v.state, v.derivScratch, v);
        const accelAxial = Math.max(0, v.specificForceBodyMS2[0]!);
        const vNext = v.railRelSpeedMS + accelAxial * dt;
        v.railDistanceTravelledM += 0.5 * (v.railRelSpeedMS + vNext) * dt;
        v.railRelSpeedMS = vNext;
        if (v.railDistanceTravelledM >= railLengthM) {
          v.onRail = false;
        }
      }
    }

    // 解析指数离散兜底（仅对 tau < 4*dt 的超快作动器）
    if (!v.finContinuousFlags[0]) {
      v.state[v.finActOffset] = stepExactDiscreteActuator(
        v.state[v.finActOffset]!,
        v.zohDeltaECmd,
        dt,
        v.finSpecs[0]
      );
    }
    if (!v.finContinuousFlags[1]) {
      v.state[v.finActOffset + 1] = stepExactDiscreteActuator(
        v.state[v.finActOffset + 1]!,
        v.zohDeltaRCmd,
        dt,
        v.finSpecs[1]
      );
    }
    if (!v.finContinuousFlags[2]) {
      v.state[v.finActOffset + 2] = stepExactDiscreteActuator(
        v.state[v.finActOffset + 2]!,
        v.zohDeltaACmd,
        dt,
        v.finSpecs[2]
      );
    }
    for (let i = 0; i < v.vaneCount; i++) {
      if (!v.vaneContinuousFlags[i]) {
        v.state[v.vaneActOffset + i] = stepExactDiscreteActuator(
          v.state[v.vaneActOffset + i]!,
          v.zohVaneCmds[i]!,
          dt,
          v.vaneSpecs[i]!
        );
      }
    }

    // 惰性标记步末遥测脏位：仅在下次 200Hz 传感器采样或外部视图/快照读取时刷新，消除奇数拍多余第 5 次全量导数求值
    v.lastStateTimeSec = tStart + dt;
    v.telemetryDirty = true;
    v.k1CacheValid = false;
    v.stepCount++;

    // 4. 步内精确三次 Hermite CPA 结算（若绑定了目标，零堆分配）
    const cpaTgt = v.targetRef;
    if (cpaTgt && !v.cpaReached) {
      const tgt = cpaTgt;
      quatRotateBodyToNed(v.velNedTmp, v.state, v.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

      vec3Sub(v.relPos0Tmp, v.prevPosNedM, v.prevTgtPosNedM);
      vec3Sub(v.relVel0Tmp, v.prevVelNedMS, v.prevTgtVelNedMS);

      v.relPos1Tmp[0] = v.state[STATE_IDX_POS]! - tgt.posNedM[0]!;
      v.relPos1Tmp[1] = v.state[STATE_IDX_POS + 1]! - tgt.posNedM[1]!;
      v.relPos1Tmp[2] = v.state[STATE_IDX_POS + 2]! - tgt.posNedM[2]!;
      vec3Sub(v.relVel1Tmp, v.velNedTmp, tgt.velNedMS);

      const cpa = solveCubicHermiteCPAInPlace(
        v.relPos0Tmp,
        v.relVel0Tmp,
        v.relPos1Tmp,
        v.relVel1Tmp,
        dt,
        v.cpaScratch
      );

      if (cpa.distanceM < v.bestCpaDistanceM) {
        v.bestCpaDistanceM = cpa.distanceM;
      }

      const range1 = vec3Norm(v.relPos1Tmp);
      v.lastRangeToTargetM = range1;

      // 接近速度 Vc = -(r · v_r) / R
      const vc1 = range1 > 1e-6 ? -vec3Dot(v.relPos1Tmp, v.relVel1Tmp) / range1 : 0;
      if (vc1 > 20) {
        v.hadClosingApproach = true;
      }
      // 当曾经处于接近状态且现在经过最近点开始远离（Vc <= 0 或距离开始回升且小于 200m）判定抵达 CPA
      if (
        v.hadClosingApproach &&
        ((v.prevClosingSpeedMS > 0 && vc1 <= 0) ||
          (cpa.tOffsetSec < dt && cpa.tOffsetSec > 0 && range1 < 200 && range1 > cpa.distanceM + 0.05))
      ) {
        v.cpaReached = true;
      }
      v.prevClosingSpeedMS = vc1;
    }
  }
}
