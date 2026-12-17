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
  type SixDofLoads
} from '../dynamics/SixDofBody.js';
import {
  FighterTvcFcs,
  type FighterPilotCommand
} from '../fcs/FighterTvcFcs.js';
import {
  ThreeLoopAutopilot,
  type VehicleAutopilotAccelCommand
} from '../fcs/ThreeLoopAutopilot.js';
import {
  VehicleGuidance,
  type VehicleGuidanceMode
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
import { createVec3, vec3Add, vec3Cross, vec3Dot, vec3Norm, vec3Sub, vec3Zero } from '../math/vec3.js';
import {
  createJetVanesEvaluation,
  type JetVanes,
  type JetVanesEvaluation
} from '../propulsion/JetVanes.js';
import {
  createSolidRocketEvalResult,
  type SolidRocketEvalResult,
  type SolidRocketMotor
} from '../propulsion/SolidRocketMotor.js';
import {
  createTurbofanDiscreteState,
  createTurbofanEvalResult,
  type TurbofanDiscreteState,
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
import { SensorBus } from '../sensors/SensorBus.js';
import { TrackerSensorModel } from '../sensors/TrackerSensor.js';
import { solveTrimLM } from '../tools/Trimmer.js';
import { solveCubicHermiteCPA } from './HermiteCPA.js';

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
  /** 是否使用 LM 自动求解平飞初始配平 */
  readonly autoTrim?: boolean;
  /** 是否启用 100Hz 离散矢量飞控 */
  readonly enableFcs?: boolean;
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
  readonly rk4: FixedStepRK4<FighterEntity>;
  readonly surfSpecs: readonly [ActuatorSpec, ActuatorSpec, ActuatorSpec];
  readonly nozzleSpecs: readonly ActuatorSpec[];
  readonly nozzleContinuousFlags: readonly boolean[];

  // 离散状态（步边界更新，步内严格 ZOH）
  pilotCommand: FighterPilotCommand;
  readonly gearControl: GearControlInput;
  readonly discreteEngines: TurbofanDiscreteState[];
  readonly engineGrossThrustsN: Float64Array;
  readonly zohDrydenNoise: Float64Array;
  readonly zohNozzleCmds: Float64Array[];
  zohDeltaECmd: number;
  zohDeltaACmd: number;
  zohDeltaRCmd: number;
  zohThrottleCmd: number;

  // 预分配热路径工作区
  readonly atm: AtmosphereSample;
  readonly aeroIn: AeroEvalInput;
  readonly ledger: AeroTelemetryLedger;
  readonly propOut: PropulsionOutput;
  readonly tfScratch: TurbofanEvalResult;
  readonly gearOut: LandingGearOutput;
  readonly massSnap: MassSnapshot;
  readonly gustBodyTmp: Float64Array;
  readonly airVelBodyTmp: Float64Array;
  readonly velNedTmp: Float64Array;
  readonly specificForceBodyMS2: Float64Array;
  readonly lastOmegaDotRadS2: Float64Array;
  readonly nozzleDeflViews: Float64Array[];
  readonly derivScratch: Float64Array;
  outDerivRef: Float64Array | null;

  // 计数与遥测缓存
  stepCount: number;
  fcsTickCounter: number;
  lastAlphaRad: number;
  lastBetaRad: number;
  lastAirspeedMS: number;
  lastMach: number;
  lastDynamicPressurePa: number;
  lastFidelity: FidelityTag;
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

  mounted: boolean;
  carrierId?: string;
  hardpointId?: string;
  targetId?: string;
  guidanceMode: VehicleGuidanceMode;
  ignited: boolean;
  releaseTimeSec: number;
  ignitionTimeSec: number;
  guidanceInhibitUntilSec: number;
  railDistanceTravelledM: number;

  // 联合连续状态切片偏移
  readonly finActOffset: number; // [deltaE, deltaR, deltaA]
  readonly vaneActOffset: number;
  readonly vaneCount: number;
  readonly drydenOffset: number;
  readonly totalStateDim: number;

  readonly state: Float64Array;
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

  // 预分配热路径工作区
  readonly atm: AtmosphereSample;
  readonly aeroIn: AeroEvalInput;
  readonly ledger: AeroTelemetryLedger;
  readonly rocketRes: SolidRocketEvalResult;
  readonly vaneEval?: JetVanesEvaluation;
  readonly propOut: PropulsionOutput;
  readonly massSnap: MassSnapshot;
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
  outDerivRef: Float64Array | null;

  // 统计与 CPA 追踪
  stepCount: number;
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
    const tgt: TargetEntity = {
      id: opts.id,
      posNedM: createVec3(opts.initialPosNedM[0], opts.initialPosNedM[1], opts.initialPosNedM[2]),
      velNedMS: createVec3(opts.initialVelNedMS[0], opts.initialVelNedMS[1], opts.initialVelNedMS[2]),
      accelNedMS2: opts.accelNedMS2
        ? createVec3(opts.accelNedMS2[0], opts.accelNedMS2[1], opts.accelNedMS2[2])
        : createVec3()
    };
    this.targets.set(opts.id, tgt);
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
    const sensorBus = new SensorBus({
      imuPositionM: airframe.imuPosition,
      delaySec: 0,
      noisy: false,
      seed: Math.floor(this.prng.nextUniform() * 1e9) + 1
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

    const atm = evaluateISA1976(opts.initialAltitudeM, createAtmosphereSample());
    const vt = opts.initialMach * atm.speedOfSoundMS;
    const heading = opts.initialHeadingRad ?? 0;

    // 默认初始平飞状态
    let alphaInit = opts.initialAlphaRad ?? 0.04;
    let throttleInit = 0.45;
    let deltaEInit = -0.02;

    if (opts.autoTrim) {
      const trimSol = this.solveFighterLevelTrim(
        body,
        aero,
        units,
        opts.initialMach,
        opts.initialAltitudeM
      );
      if (trimSol) {
        alphaInit = opts.initialAlphaRad ?? trimSol.alphaRad;
        throttleInit = trimSol.throttle;
        deltaEInit = trimSol.deltaERad;
      }
    }

    const posInit = opts.initialPosNedM ?? [0, 0, -opts.initialAltitudeM];
    state[STATE_IDX_POS] = posInit[0];
    state[STATE_IDX_POS + 1] = posInit[1];
    state[STATE_IDX_POS + 2] = posInit[2];
    quatFromEulerZYX(state, heading, alphaInit, 0, STATE_IDX_QUAT);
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
      enableFcs: opts.enableFcs ?? false,
      tireOffset,
      spoolOffset,
      surfActOffset,
      nozzleActOffset,
      totalNozzleAxes,
      drydenOffset,
      totalStateDim,
      state,
      rk4: new FixedStepRK4<FighterEntity>(totalStateDim),
      surfSpecs: [
        airframe.actuators.elevator,
        airframe.actuators.aileron,
        airframe.actuators.rudder
      ],
      nozzleSpecs,
      nozzleContinuousFlags,
      pilotCommand: {
        mode: 'normal',
        pitchStick: 0,
        rollStick: 0,
        yawPedal: 0,
        throttle: throttleInit
      },
      gearControl: createDefaultGearControl(),
      discreteEngines,
      engineGrossThrustsN: new Float64Array(units.length),
      zohDrydenNoise: createVec3(),
      zohNozzleCmds,
      zohDeltaECmd: deltaEInit,
      zohDeltaACmd: 0,
      zohDeltaRCmd: 0,
      zohThrottleCmd: throttleInit,
      atm: createAtmosphereSample(),
      aeroIn: createAeroEvalInput(),
      ledger: createAeroTelemetryLedger(),
      propOut: createPropulsionOutput(),
      tfScratch: createTurbofanEvalResult(),
      gearOut: gear.createOutput(),
      massSnap: createMassSnapshot(),
      gustBodyTmp: createVec3(),
      airVelBodyTmp: createVec3(),
      velNedTmp: createVec3(),
      specificForceBodyMS2: createVec3(0, 0, -G0),
      lastOmegaDotRadS2: createVec3(),
      nozzleDeflViews,
      derivScratch: new Float64Array(totalStateDim),
      outDerivRef: null,
      stepCount: 0,
      fcsTickCounter: 0,
      lastAlphaRad: alphaInit,
      lastBetaRad: 0,
      lastAirspeedMS: vt,
      lastMach: opts.initialMach,
      lastDynamicPressurePa: 0.5 * atm.densityKgM3 * vt * vt,
      lastFidelity: 'placeholder'
    };

    // 评估一次初始快照刷新 activeFidelity 与 specificForce
    this.evaluateFighterDerivative(this.timeSec, entity.state, entity.derivScratch, entity);

    this.fighters.set(opts.id, entity);
    return opts.id;
  }

  private solveFighterLevelTrim(
    body: SixDofBody<FighterEntity>,
    aero: ReturnType<typeof buildAirframeAeroEngine>,
    units: readonly BuiltTurbofanUnit[],
    mach: number,
    altitudeM: number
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
          aeroIn.altitudeAglM = altitudeM;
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

    const veh = this.createVehicleEntity({
      id: opts.id,
      vehicleAsset: opts.vehicleAsset,
      engineAsset: opts.engineAsset,
      mounted: true,
      carrierId: opts.carrierId,
      hardpointId: opts.hardpointId,
      targetId: opts.targetId,
      guidanceMode: opts.guidanceMode ?? 'direct_apn',
      ignited: false
    });

    this.vehicles.set(opts.id, veh);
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
      ignited: opts.ignited ?? true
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
      quatFromEulerZYX(veh.state, yaw, pitch, 0, STATE_IDX_QUAT);
    }

    veh.state[STATE_IDX_VEL] = speed;
    veh.state[STATE_IDX_VEL + 1] = 0;
    veh.state[STATE_IDX_VEL + 2] = 0;

    veh.releaseTimeSec = this.timeSec;
    veh.ignitionTimeSec = this.timeSec;
    veh.guidanceInhibitUntilSec = this.timeSec;
    veh.prevPosNedM.set(opts.initialPosNedM);
    veh.prevVelNedMS.set(opts.initialVelNedMS);

    this.evaluateVehicleDerivative(this.timeSec, veh.state, veh.derivScratch, veh);
    this.vehicles.set(opts.id, veh);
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
    const sensorBus = new SensorBus({
      imuPositionM: comp.vehicle.imuPosition,
      delaySec: 0,
      noisy: false,
      seed: Math.floor(this.prng.nextUniform() * 1e9) + 7
    });

    return {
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
      mounted: params.mounted,
      carrierId: params.carrierId,
      hardpointId: params.hardpointId,
      targetId: params.targetId,
      guidanceMode: params.guidanceMode,
      ignited: params.ignited,
      releaseTimeSec: 0,
      ignitionTimeSec: 0,
      guidanceInhibitUntilSec: 0,
      railDistanceTravelledM: 0,
      finActOffset,
      vaneActOffset,
      vaneCount,
      drydenOffset,
      totalStateDim,
      state,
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
      rocketRes: createSolidRocketEvalResult(),
      vaneEval: vaneCount > 0 ? createJetVanesEvaluation(vaneCount) : undefined,
      propOut: createPropulsionOutput(),
      massSnap: createMassSnapshot(),
      gustBodyTmp: createVec3(),
      airVelBodyTmp: createVec3(),
      velNedTmp: createVec3(),
      prevPosNedM: createVec3(),
      prevVelNedMS: createVec3(),
      prevTgtPosNedM: createVec3(),
      prevTgtVelNedMS: createVec3(),
      relPos0Tmp: createVec3(),
      relVel0Tmp: createVec3(),
      relPos1Tmp: createVec3(),
      relVel1Tmp: createVec3(),
      specificForceBodyMS2: createVec3(),
      lastOmegaDotRadS2: createVec3(),
      vaneDeflTmp: new Float64Array(vaneCount),
      derivScratch: new Float64Array(totalStateDim),
      outDerivRef: null,
      stepCount: 0,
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
    veh.railDistanceTravelledM = 0;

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

    this.evaluateVehicleDerivative(this.timeSec, veh.state, veh.derivScratch, veh);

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

  public getFighterTelemetry(fighterId: string): FighterTelemetry {
    const f = this.fighters.get(fighterId);
    if (!f) throw new Error(`Fighter "${fighterId}" not found`);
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

    // 1. 记录目标步初位置/速度并推进目标 400Hz
    for (const veh of this.vehicles.values()) {
      if (!veh.mounted && veh.targetId) {
        const tgt = this.targets.get(veh.targetId);
        if (tgt) {
          veh.prevTgtPosNedM.set(tgt.posNedM);
          veh.prevTgtVelNedMS.set(tgt.velNedMS);
        }
      }
    }

    for (const tgt of this.targets.values()) {
      for (let i = 0; i < 3; i++) {
        const v0 = tgt.velNedMS[i]!;
        const a = tgt.accelNedMS2[i]!;
        tgt.posNedM[i] = tgt.posNedM[i]! + v0 * dtMaster + 0.5 * a * dtMaster * dtMaster;
        tgt.velNedMS[i] = v0 + a * dtMaster;
      }
    }

    // 2. 推进全部自由飞行验证弹（400Hz）
    for (const veh of this.vehicles.values()) {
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
      for (const fighter of this.fighters.values()) {
        this.stepFighter200Hz(fighter, tFighterStart, dtFighter);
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
    const rawV = Math.hypot(u, v, w);

    // 叠加连续 Dryden 湍流阵风
    evaluateDrydenGustBody(f.gustBodyTmp, state, rawV, this.drydenConfig, 0, f.drydenOffset);
    const ua = u - f.gustBodyTmp[0]!;
    const va = v - f.gustBodyTmp[1]!;
    const wa = w - f.gustBodyTmp[2]!;
    const airspeed = Math.hypot(ua, va, wa);
    const alpha = Math.atan2(wa, Math.max(Math.abs(ua), 1e-6) * (ua >= 0 ? 1 : -1));
    const beta = Math.asin(clampValue(va / Math.max(airspeed, 1e-6), -1, 1));
    const mach = airspeed / atm.speedOfSoundMS;

    f.aeroIn.airspeedMS = airspeed;
    f.aeroIn.alphaRad = alpha;
    f.aeroIn.betaRad = beta;
    f.aeroIn.alphaDotRadS = 0;
    f.aeroIn.mach = mach;
    f.aeroIn.densityKgM3 = atm.densityKgM3;
    f.aeroIn.altitudeAglM = Math.max(0, altM);
    f.aeroIn.pRadS = state[STATE_IDX_OMEGA]!;
    f.aeroIn.qRadS = state[STATE_IDX_OMEGA + 1]!;
    f.aeroIn.rRadS = state[STATE_IDX_OMEGA + 2]!;
    f.aeroIn.deltaERad = state[f.surfActOffset]!;
    f.aeroIn.deltaARad = state[f.surfActOffset + 1]!;
    f.aeroIn.deltaRRad = state[f.surfActOffset + 2]!;
    f.aeroIn.powerOn = true;
    f.aeroIn.cgM.set(mass.cgM);

    f.aero.evaluate(f.aeroIn, f.ledger);
    vec3Add(outLoads.forceBodyN, outLoads.forceBodyN, f.ledger.forceBodyN);
    vec3Add(outLoads.momentCgNm, outLoads.momentCgNm, f.ledger.momentCgNm);

    // 涡扇推进 + 通用多轴铰接矢量喷口
    f.airVelBodyTmp[0] = ua;
    f.airVelBodyTmp[1] = va;
    f.airVelBodyTmp[2] = wa;

    let nozzleOffset = f.nozzleActOffset;
    let totalFuelFlowKgS = 0;
    for (let i = 0; i < f.units.length; i++) {
      const unit = f.units[i]!;
      const view = f.nozzleDeflViews[i]!;
      for (let j = 0; j < view.length; j++) {
        view[j] = state[nozzleOffset + j]!;
      }
      nozzleOffset += view.length;

      unit.engine.evaluateWithNozzleInPlace(
        {
          spoolState: clampValue(state[f.spoolOffset + i]!, 0, 1),
          discrete: f.discreteEngines[i]!,
          mach,
          altitudeM: altM,
          airDensityKgM3: atm.densityKgM3,
          airspeedBodyMS: f.airVelBodyTmp,
          cgM: mass.cgM
        },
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

    // 起落架（仅在未禁用接地时评估）
    if (!this.disableGroundContact) {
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
    f.outDerivRef = outDeriv;
    f.body.computeDerivative(t, state, outDeriv, {
      gravityMode: 'inverse_square',
      discreteCtx: f,
      evaluator: this.fighterLoadsEvaluator
    });
    f.lastOmegaDotRadS2[0] = outDeriv[STATE_IDX_OMEGA]!;
    f.lastOmegaDotRadS2[1] = outDeriv[STATE_IDX_OMEGA + 1]!;
    f.lastOmegaDotRadS2[2] = outDeriv[STATE_IDX_OMEGA + 2]!;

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

    // Dryden 5 态连续滤波导数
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
    if (!this.disableGroundContact) {
      f.gear.postStepProject(state, f.tireOffset);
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
    // 1. 离散 100Hz 飞控更新（每 2 个 200Hz 步执行 1 次并 ZOH）
    if (f.enableFcs && f.fcsTickCounter % 2 === 0) {
      const mass = f.body.evaluateMass(f.state, f.massSnap);
      const inertiaDiag = createVec3(mass.inertia[0]!, mass.inertia[4]!, mass.inertia[8]!);
      const fcsOut = f.fcs.step({
        dtSec: dtBase * 2,
        pilot: f.pilotCommand,
        airspeedMS: f.lastAirspeedMS,
        alphaRad: f.lastAlphaRad,
        betaRad: f.lastBetaRad,
        mach: f.lastMach,
        dynamicPressurePa: f.lastDynamicPressurePa,
        nzG: -f.specificForceBodyMS2[2]! / G0,
        omegaBodyRadS: f.state.subarray(STATE_IDX_OMEGA, STATE_IDX_OMEGA + 3),
        quat: f.state.subarray(STATE_IDX_QUAT, STATE_IDX_QUAT + 4),
        cgM: mass.cgM,
        inertiaDiagKgM2: inertiaDiag,
        engineGrossThrustsN: f.engineGrossThrustsN
      });
      f.zohDeltaECmd = fcsOut.deltaECmdRad;
      f.zohDeltaACmd = fcsOut.deltaACmdRad;
      f.zohDeltaRCmd = fcsOut.deltaRCmdRad;
      f.zohThrottleCmd = fcsOut.throttleCmd;
      for (let i = 0; i < fcsOut.nozzleAngleCmdsRad.length; i++) {
        f.zohNozzleCmds[i]!.set(fcsOut.nozzleAngleCmdsRad[i]!);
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
      f.units[i]!.engine.updateDiscreteState(
        f.discreteEngines[i]!,
        f.zohThrottleCmd,
        f.state[f.spoolOffset + i]!,
        dtBase,
        hasFuel
      );
    }

    sampleDrydenNoiseZOH(f.zohDrydenNoise, this.prng, dtBase, this.drydenConfig.enabled);

    // 3. 接地子步判定（固定 N × 200Hz 耦合积分，步内 ZOH）
    let nSub = 1;
    if (!this.disableGroundContact) {
      const mass = f.body.evaluateMass(f.state, f.massSnap);
      if (f.gear.shouldUseContactSubsteps(f.state, mass, dtBase, f.gearControl.deployed)) {
        nSub = f.gear.substepsOnContact;
      }
    }
    const dtSub = dtBase / nSub;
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

    // 步末用最终状态刷新一次比力与遥测账本（避免保留 RK4 k4 中间试算态）
    this.evaluateFighterDerivative(tStart + dtBase, f.state, f.derivScratch, f);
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
    const rawV = Math.hypot(u, vv, w);

    // 连续 Dryden 阵风叠加
    evaluateDrydenGustBody(v.gustBodyTmp, state, rawV, this.drydenConfig, 0, v.drydenOffset);
    const ua = u - v.gustBodyTmp[0]!;
    const va = vv - v.gustBodyTmp[1]!;
    const wa = w - v.gustBodyTmp[2]!;
    const airspeed = Math.hypot(ua, va, wa);
    const alpha = Math.atan2(wa, Math.max(Math.abs(ua), 1e-6) * (ua >= 0 ? 1 : -1));
    const beta = Math.asin(clampValue(va / Math.max(airspeed, 1e-6), -1, 1));
    const mach = airspeed / atm.speedOfSoundMS;

    // 1. 固体火箭推进评估（含背压 T(h) 与熄火严格清零）
    const burnElapsed = v.ignited ? Math.max(0, t - v.ignitionTimeSec) : 0;
    const remProp = state[STATE_IDX_VAR_MASS]!;
    v.motor.evaluateInPlace(
      {
        ignited: v.ignited,
        burnElapsedSec: burnElapsed,
        remainingPropellantKg: remProp,
        ambientPressurePa: atm.pressurePa,
        cgM: mass.cgM
      },
      v.rocketRes
    );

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
    v.aeroIn.cgM.set(mass.cgM);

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
    v.outDerivRef = outDeriv;
    v.body.computeDerivative(t, state, outDeriv, {
      gravityMode: 'inverse_square',
      discreteCtx: v,
      evaluator: this.vehicleLoadsEvaluator
    });
    v.lastOmegaDotRadS2[0] = outDeriv[STATE_IDX_OMEGA]!;
    v.lastOmegaDotRadS2[1] = outDeriv[STATE_IDX_OMEGA + 1]!;
    v.lastOmegaDotRadS2[2] = outDeriv[STATE_IDX_OMEGA + 2]!;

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

    // Dryden 5 态连续滤波导数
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

    // 1. 每 2 主拍（200Hz = 0.005s）离散更新制导与三回路自驾，步内严格 ZOH
    if (v.stepCount % 2 === 0) {
      const mass = v.body.evaluateMass(v.state, v.massSnap);
      const inertiaDiag = createVec3(mass.inertia[0]!, mass.inertia[4]!, mass.inertia[8]!);

      let accelCmd: VehicleAutopilotAccelCommand;
      if (v.manualAccelCmd) {
        accelCmd = v.manualAccelCmd;
      } else if (v.targetId) {
        const tgt = this.targets.get(v.targetId);
        if (tgt) {
          const meas = v.tracker.measure(
            v.prevPosNedM,
            v.prevVelNedMS,
            v.state.subarray(STATE_IDX_QUAT, STATE_IDX_QUAT + 4),
            tgt.posNedM,
            tgt.velNedMS,
            tStart,
            this.prng
          );
          accelCmd = v.guidance.compute({
            timeSinceLaunchSec: Math.max(0, tStart - v.releaseTimeSec),
            guidanceActive: tStart >= v.guidanceInhibitUntilSec - 1e-12,
            selfPosNedM: v.prevPosNedM,
            selfVelNedMS: v.prevVelNedMS,
            selfQuat: v.state.subarray(STATE_IDX_QUAT, STATE_IDX_QUAT + 4),
            tracker: meas,
            targetAccelEstNedMS2: tgt.accelNedMS2
          });
        } else {
          accelCmd = { normalAccelCmdMS2: 0, lateralAccelCmdMS2: 0, rollRateCmdRadS: 0 };
        }
      } else {
        accelCmd = { normalAccelCmdMS2: 0, lateralAccelCmdMS2: 0, rollRateCmdRadS: 0 };
      }

      const apOut = v.autopilot.step({
        dtSec: dt * 2,
        command: accelCmd,
        accelBodyMS2: v.specificForceBodyMS2,
        omegaBodyRadS: v.state.subarray(STATE_IDX_OMEGA, STATE_IDX_OMEGA + 3),
        airspeedMS: v.lastSpeedMS,
        mach: v.lastMach,
        dynamicPressurePa: v.lastDynamicPressurePa,
        massKg: mass.totalMassKg,
        inertiaDiagKgM2: inertiaDiag,
        cgXM: mass.cgM[0]!,
        rocketThrustN: v.rocketRes.thrustN
      });

      v.zohDeltaECmd = apOut.deltaECmdRad;
      v.zohDeltaRCmd = apOut.deltaRCmdRad;
      v.zohDeltaACmd = apOut.deltaACmdRad;
      v.zohVaneCmds.set(apOut.jetVaneCmdsRad);
    }

    // 2. 步边界 Dryden ZOH 白噪声采样
    sampleDrydenNoiseZOH(v.zohDrydenNoise, this.prng, dt, this.drydenConfig.enabled);

    // 3. 400Hz RK4 积分
    v.rk4.step(tStart, dt, v.state, this.evaluateVehicleDerivative, v, this.postStepVehicle);

    // 滑轨约束阶段：离轨前抑制滑轨滚动角速率，累计算离轨距离
    if (v.railDistanceTravelledM < v.vehicleAsset.launchDynamics.railLengthM) {
      const accelAxial = Math.max(0, v.specificForceBodyMS2[0]!);
      v.railDistanceTravelledM += Math.max(10, accelAxial * 0.1 + 15) * dt;
      v.state[STATE_IDX_OMEGA] = v.state[STATE_IDX_OMEGA]! * 0.5;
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

    // 步末刷新最终状态遥测账本
    this.evaluateVehicleDerivative(tStart + dt, v.state, v.derivScratch, v);
    v.stepCount++;

    // 4. 步内精确三次 Hermite CPA 结算（若绑定了目标）
    if (v.targetId && !v.cpaReached) {
      const tgt = this.targets.get(v.targetId);
      if (tgt) {
        quatRotateBodyToNed(v.velNedTmp, v.state, v.state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

        vec3Sub(v.relPos0Tmp, v.prevPosNedM, v.prevTgtPosNedM);
        vec3Sub(v.relVel0Tmp, v.prevVelNedMS, v.prevTgtVelNedMS);

        v.relPos1Tmp[0] = v.state[STATE_IDX_POS]! - tgt.posNedM[0]!;
        v.relPos1Tmp[1] = v.state[STATE_IDX_POS + 1]! - tgt.posNedM[1]!;
        v.relPos1Tmp[2] = v.state[STATE_IDX_POS + 2]! - tgt.posNedM[2]!;
        vec3Sub(v.relVel1Tmp, v.velNedTmp, tgt.velNedMS);

        const cpa = solveCubicHermiteCPA(
          v.relPos0Tmp,
          v.relVel0Tmp,
          v.relPos1Tmp,
          v.relVel1Tmp,
          dt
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
}
