import type { FidelityTag, GearControlInput } from '@aerovec/core';
import type { FighterFcsMode, FighterPilotCommand } from '@aerovec/core/fcs';
import type {
  FighterRuntimeView,
  SimulationWorldSnapshot,
  TargetRuntimeView,
  VehicleRuntimeView
} from '@aerovec/core/world';
import type { ScenarioId, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';

/**
 * 零拷贝 Transferable ArrayBuffer 双缓冲遥测帧布局（Float64Array，不依赖 SharedArrayBuffer/COOP/COEP）。
 * 使用 Float64 保持大空域 NED 坐标全精度，供 Three.js 浮动原点减法彻底消除单精度抖动。
 */
export const MAX_TELEMETRY_VEHICLES = 4;
export const MAX_TELEMETRY_TARGETS = 2;
export const VEHICLE_BLOCK_STRIDE = 28;
export const TARGET_BLOCK_STRIDE = 8;

export const TELEMETRY_FRAME_FLOATS = 240;
export const TELEMETRY_FRAME_BYTES = TELEMETRY_FRAME_FLOATS * Float64Array.BYTES_PER_ELEMENT;

// ==================== Header (0..15) ====================
export const TF_SEQ = 0;
export const TF_TIME_SEC = 1;
export const TF_SIM_SPEED_RATIO = 2;
export const TF_PAUSED = 3;
export const TF_PROTECTIVE_SLOWMO = 4;
export const TF_PHYS_MS_PER_SIM_SEC = 5;
export const TF_FIGHTER_STEP_COUNT = 6;
export const TF_CUSTOM_FCS_ACTIVE = 7;
export const TF_VEHICLE_COUNT = 8;
export const TF_TARGET_COUNT = 9;
export const TF_SCENARIO_INDEX = 10;
export const TF_WALL_TIME_MS = 11;
export const TF_LAST_BATCH_TICKS = 12;
export const TF_LAST_BATCH_MS = 13;

// ==================== Fighter Core + Propulsion + Gear (16..59) ====================
export const TF_F_POS_N = 16;
export const TF_F_POS_E = 17;
export const TF_F_POS_D = 18;
export const TF_F_VEL_N = 19;
export const TF_F_VEL_E = 20;
export const TF_F_VEL_D = 21;
export const TF_F_Q0 = 22;
export const TF_F_Q1 = 23;
export const TF_F_Q2 = 24;
export const TF_F_Q3 = 25;
export const TF_F_P = 26;
export const TF_F_Q = 27;
export const TF_F_R = 28;
export const TF_F_AIRSPEED = 29;
export const TF_F_MACH = 30;
export const TF_F_ALT = 31;
export const TF_F_AGL = 32;
export const TF_F_ALPHA = 33;
export const TF_F_BETA = 34;
export const TF_F_QBAR = 35;
export const TF_F_NZ = 36;
export const TF_F_MASS = 37;
export const TF_F_FUEL = 38;
export const TF_F_FUEL_MAX = 39;
export const TF_F_FIDELITY = 40;
export const TF_F_DELTA_E = 41;
export const TF_F_DELTA_A = 42;
export const TF_F_DELTA_R = 43;
export const TF_F_THROTTLE = 44;
export const TF_F_MODE = 45;
export const TF_F_NOZZLE_COUNT = 46;
export const TF_F_NOZZLE_0 = 47;
export const TF_F_NOZZLE_1 = 48;
export const TF_F_NOZZLE_2 = 49;
export const TF_F_NOZZLE_3 = 50;
export const TF_F_ENGINE_COUNT = 51;
export const TF_F_AB_MASK = 52;
export const TF_F_SPOOL = 53;
export const TF_F_GROSS_THRUST = 54;
export const TF_F_GEAR_DEPLOYED = 55;
export const TF_F_GEAR_CONTACT = 56;
export const TF_F_STORES_MASK = 57;

// ==================== Aero Telemetry Ledger (60..87) ====================
export const TF_L_WEIGHT = 60;
export const TF_L_W_ALPHA = 61;
export const TF_L_W_BETA = 62;
export const TF_L_W_MACH = 63;
export const TF_L_TABLE_CX = 64;
export const TF_L_TABLE_CY = 65;
export const TF_L_TABLE_CZ = 66;
export const TF_L_TABLE_CL = 67;
export const TF_L_TABLE_CM = 68;
export const TF_L_TABLE_CN = 69;
export const TF_L_FB_CX = 70;
export const TF_L_FB_CY = 71;
export const TF_L_FB_CZ = 72;
export const TF_L_FB_CL = 73;
export const TF_L_FB_CM = 74;
export const TF_L_FB_CN = 75;
export const TF_L_TOT_CX = 76;
export const TF_L_TOT_CY = 77;
export const TF_L_TOT_CZ = 78;
export const TF_L_TOT_CL = 79;
export const TF_L_TOT_CM = 80;
export const TF_L_TOT_CN = 81;
export const TF_L_IGE_DCD = 82;
export const TF_L_STORE_DCD = 83;

// ==================== Vehicles (96..207, 4 x 28) ====================
export const TF_VEHICLES_OFFSET = 96;
export const V_OFF_FLAGS = 0; // bit0=mounted, bit1=onRail, bit2=burning, bit3=guidance, bit4=cpaReached
export const V_OFF_POS_N = 1;
export const V_OFF_POS_E = 2;
export const V_OFF_POS_D = 3;
export const V_OFF_VEL_N = 4;
export const V_OFF_VEL_E = 5;
export const V_OFF_VEL_D = 6;
export const V_OFF_Q0 = 7;
export const V_OFF_Q1 = 8;
export const V_OFF_Q2 = 9;
export const V_OFF_Q3 = 10;
export const V_OFF_P = 11;
export const V_OFF_Q = 12;
export const V_OFF_R = 13;
export const V_OFF_SPEED = 14;
export const V_OFF_MACH = 15;
export const V_OFF_ALT = 16;
export const V_OFF_ALPHA = 17;
export const V_OFF_BETA = 18;
export const V_OFF_NZ = 19;
export const V_OFF_NLAT = 20;
export const V_OFF_MASS = 21;
export const V_OFF_FIN_E = 22;
export const V_OFF_FIN_R = 23;
export const V_OFF_FIN_A = 24;
export const V_OFF_VANE_FORCE = 25;
export const V_OFF_BEST_CPA = 26;
export const V_OFF_RANGE = 27;

export const V_FLAG_MOUNTED = 1 << 0;
export const V_FLAG_ON_RAIL = 1 << 1;
export const V_FLAG_BURNING = 1 << 2;
export const V_FLAG_GUIDANCE = 1 << 3;
export const V_FLAG_CPA_REACHED = 1 << 4;

// ==================== Targets (216..231, 2 x 8) ====================
export const TF_TARGETS_OFFSET = 216;
export const T_OFF_POS_N = 0;
export const T_OFF_POS_E = 1;
export const T_OFF_POS_D = 2;
export const T_OFF_VEL_N = 3;
export const T_OFF_VEL_E = 4;
export const T_OFF_VEL_D = 5;
export const T_OFF_ACTIVE = 6;

export const FIDELITY_TO_CODE: Readonly<Record<FidelityTag, number>> = {
  wind_tunnel: 0,
  synthetic_extension: 1,
  parametric_open: 2,
  illustrative: 3,
  placeholder: 4
};

export const CODE_TO_FIDELITY: readonly FidelityTag[] = [
  'wind_tunnel',
  'synthetic_extension',
  'parametric_open',
  'illustrative',
  'placeholder'
];

export const MODE_TO_CODE: Readonly<Record<FighterFcsMode, number>> = {
  normal: 0,
  envelope_off: 1,
  post_stall: 2,
  spin_entry: 3,
  spin_recovery: 4
};

export const CODE_TO_MODE: readonly FighterFcsMode[] = [
  'normal',
  'envelope_off',
  'post_stall',
  'spin_entry',
  'spin_recovery'
];

export function fidelityFromCode(code: number): FidelityTag {
  return CODE_TO_FIDELITY[Math.round(code)] ?? 'placeholder';
}

export function modeFromCode(code: number): FighterFcsMode {
  return CODE_TO_MODE[Math.round(code)] ?? 'normal';
}

export interface PackHeaderInfo {
  readonly seq: number;
  readonly timeSec: number;
  readonly simSpeedRatio: number;
  readonly paused: boolean;
  readonly protectiveSlowMo: boolean;
  readonly physMsPerSimSec: number;
  readonly customFcsActive: boolean;
  readonly scenarioIndex: number;
  readonly wallTimeMs: number;
  readonly lastBatchTicks: number;
  readonly lastBatchMs: number;
}

/**
 * 零堆分配将世界运行时视图打包写入 Float64Array 遥测帧（由 Worker 转移至主线程）。
 */
export function packTelemetryFrame(
  out: Float64Array,
  header: PackHeaderInfo,
  fighter: FighterRuntimeView,
  vehicles: readonly VehicleRuntimeView[],
  targets: readonly TargetRuntimeView[]
): void {
  const vCount = Math.min(vehicles.length, MAX_TELEMETRY_VEHICLES);
  const tCount = Math.min(targets.length, MAX_TELEMETRY_TARGETS);

  out[TF_SEQ] = header.seq;
  out[TF_TIME_SEC] = header.timeSec;
  out[TF_SIM_SPEED_RATIO] = header.simSpeedRatio;
  out[TF_PAUSED] = header.paused ? 1 : 0;
  out[TF_PROTECTIVE_SLOWMO] = header.protectiveSlowMo ? 1 : 0;
  out[TF_PHYS_MS_PER_SIM_SEC] = header.physMsPerSimSec;
  out[TF_FIGHTER_STEP_COUNT] = fighter.stepCount;
  out[TF_CUSTOM_FCS_ACTIVE] = header.customFcsActive ? 1 : 0;
  out[TF_VEHICLE_COUNT] = vCount;
  out[TF_TARGET_COUNT] = tCount;
  out[TF_SCENARIO_INDEX] = header.scenarioIndex;
  out[TF_WALL_TIME_MS] = header.wallTimeMs;
  out[TF_LAST_BATCH_TICKS] = header.lastBatchTicks;
  out[TF_LAST_BATCH_MS] = header.lastBatchMs;

  out[TF_F_POS_N] = fighter.posNedM[0]!;
  out[TF_F_POS_E] = fighter.posNedM[1]!;
  out[TF_F_POS_D] = fighter.posNedM[2]!;
  out[TF_F_VEL_N] = fighter.velNedMS[0]!;
  out[TF_F_VEL_E] = fighter.velNedMS[1]!;
  out[TF_F_VEL_D] = fighter.velNedMS[2]!;
  out[TF_F_Q0] = fighter.quat[0]!;
  out[TF_F_Q1] = fighter.quat[1]!;
  out[TF_F_Q2] = fighter.quat[2]!;
  out[TF_F_Q3] = fighter.quat[3]!;
  out[TF_F_P] = fighter.omegaBodyRadS[0]!;
  out[TF_F_Q] = fighter.omegaBodyRadS[1]!;
  out[TF_F_R] = fighter.omegaBodyRadS[2]!;
  out[TF_F_AIRSPEED] = fighter.airspeedMS;
  out[TF_F_MACH] = fighter.mach;
  out[TF_F_ALT] = fighter.altitudeM;
  out[TF_F_AGL] = fighter.altitudeAglM;
  out[TF_F_ALPHA] = fighter.alphaRad;
  out[TF_F_BETA] = fighter.betaRad;
  out[TF_F_QBAR] = fighter.dynamicPressurePa;
  out[TF_F_NZ] = fighter.nzG;
  out[TF_F_MASS] = fighter.massKg;
  out[TF_F_FUEL] = fighter.fuelMassKg;
  out[TF_F_FUEL_MAX] = fighter.fuelMaxKg;
  out[TF_F_FIDELITY] = FIDELITY_TO_CODE[fighter.activeFidelity] ?? 4;
  out[TF_F_DELTA_E] = fighter.deltaERad;
  out[TF_F_DELTA_A] = fighter.deltaARad;
  out[TF_F_DELTA_R] = fighter.deltaRRad;
  out[TF_F_THROTTLE] = fighter.throttle;
  out[TF_F_MODE] = MODE_TO_CODE[fighter.pilotMode] ?? 0;
  out[TF_F_NOZZLE_COUNT] = fighter.nozzleAxisCount;
  out[TF_F_NOZZLE_0] = fighter.nozzleAxisCount > 0 ? fighter.nozzleDeflectionsRad[0]! : 0;
  out[TF_F_NOZZLE_1] = fighter.nozzleAxisCount > 1 ? fighter.nozzleDeflectionsRad[1]! : 0;
  out[TF_F_NOZZLE_2] = fighter.nozzleAxisCount > 2 ? fighter.nozzleDeflectionsRad[2]! : 0;
  out[TF_F_NOZZLE_3] = fighter.nozzleAxisCount > 3 ? fighter.nozzleDeflectionsRad[3]! : 0;
  out[TF_F_ENGINE_COUNT] = fighter.engineCount;
  out[TF_F_AB_MASK] = fighter.afterburnerLitMask;
  out[TF_F_SPOOL] = fighter.spoolMean;
  out[TF_F_GROSS_THRUST] = fighter.totalGrossThrustN;
  out[TF_F_GEAR_DEPLOYED] = fighter.gearDeployed ? 1 : 0;
  out[TF_F_GEAR_CONTACT] = fighter.gearContactCount;
  out[TF_F_STORES_MASK] = fighter.storesAttachedMask;

  const l = fighter.ledger;
  out[TF_L_WEIGHT] = l.tableWeight;
  out[TF_L_W_ALPHA] = l.wAlpha;
  out[TF_L_W_BETA] = l.wBeta;
  out[TF_L_W_MACH] = l.wMach;
  out[TF_L_TABLE_CX] = l.tableCoeffs.cx;
  out[TF_L_TABLE_CY] = l.tableCoeffs.cy;
  out[TF_L_TABLE_CZ] = l.tableCoeffs.cz;
  out[TF_L_TABLE_CL] = l.tableCoeffs.cl;
  out[TF_L_TABLE_CM] = l.tableCoeffs.cm;
  out[TF_L_TABLE_CN] = l.tableCoeffs.cn;
  out[TF_L_FB_CX] = l.fallbackCoeffs.cx;
  out[TF_L_FB_CY] = l.fallbackCoeffs.cy;
  out[TF_L_FB_CZ] = l.fallbackCoeffs.cz;
  out[TF_L_FB_CL] = l.fallbackCoeffs.cl;
  out[TF_L_FB_CM] = l.fallbackCoeffs.cm;
  out[TF_L_FB_CN] = l.fallbackCoeffs.cn;
  out[TF_L_TOT_CX] = l.totalCoeffs.cx;
  out[TF_L_TOT_CY] = l.totalCoeffs.cy;
  out[TF_L_TOT_CZ] = l.totalCoeffs.cz;
  out[TF_L_TOT_CL] = l.totalCoeffs.cl;
  out[TF_L_TOT_CM] = l.totalCoeffs.cm;
  out[TF_L_TOT_CN] = l.totalCoeffs.cn;
  out[TF_L_IGE_DCD] = l.groundEffectDeltaCd;
  out[TF_L_STORE_DCD] = l.storeDragDeltaCd;

  for (let i = 0; i < vCount; i++) {
    const v = vehicles[i]!;
    const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
    let flags = 0;
    if (v.mounted) flags |= V_FLAG_MOUNTED;
    if (v.onRail) flags |= V_FLAG_ON_RAIL;
    if (v.motorBurning) flags |= V_FLAG_BURNING;
    if (v.guidanceActive) flags |= V_FLAG_GUIDANCE;
    if (v.cpaReached) flags |= V_FLAG_CPA_REACHED;

    out[base + V_OFF_FLAGS] = flags;
    out[base + V_OFF_POS_N] = v.posNedM[0]!;
    out[base + V_OFF_POS_E] = v.posNedM[1]!;
    out[base + V_OFF_POS_D] = v.posNedM[2]!;
    out[base + V_OFF_VEL_N] = v.velNedMS[0]!;
    out[base + V_OFF_VEL_E] = v.velNedMS[1]!;
    out[base + V_OFF_VEL_D] = v.velNedMS[2]!;
    out[base + V_OFF_Q0] = v.quat[0]!;
    out[base + V_OFF_Q1] = v.quat[1]!;
    out[base + V_OFF_Q2] = v.quat[2]!;
    out[base + V_OFF_Q3] = v.quat[3]!;
    out[base + V_OFF_P] = v.omegaBodyRadS[0]!;
    out[base + V_OFF_Q] = v.omegaBodyRadS[1]!;
    out[base + V_OFF_R] = v.omegaBodyRadS[2]!;
    out[base + V_OFF_SPEED] = v.speedMS;
    out[base + V_OFF_MACH] = v.mach;
    out[base + V_OFF_ALT] = v.altitudeM;
    out[base + V_OFF_ALPHA] = v.alphaRad;
    out[base + V_OFF_BETA] = v.betaRad;
    out[base + V_OFF_NZ] = v.normalAccelG;
    out[base + V_OFF_NLAT] = v.lateralAccelG;
    out[base + V_OFF_MASS] = v.massKg;
    out[base + V_OFF_FIN_E] = v.finDeltaERad;
    out[base + V_OFF_FIN_R] = v.finDeltaRRad;
    out[base + V_OFF_FIN_A] = v.finDeltaARad;
    out[base + V_OFF_VANE_FORCE] = v.jetVaneForceNormN;
    out[base + V_OFF_BEST_CPA] = Number.isFinite(v.bestCpaDistanceM) ? v.bestCpaDistanceM : -1;
    out[base + V_OFF_RANGE] = Number.isFinite(v.rangeToTargetM) ? v.rangeToTargetM : -1;
  }

  for (let i = 0; i < tCount; i++) {
    const t = targets[i]!;
    const base = TF_TARGETS_OFFSET + i * TARGET_BLOCK_STRIDE;
    out[base + T_OFF_POS_N] = t.posNedM[0]!;
    out[base + T_OFF_POS_E] = t.posNedM[1]!;
    out[base + T_OFF_POS_D] = t.posNedM[2]!;
    out[base + T_OFF_VEL_N] = t.velNedMS[0]!;
    out[base + T_OFF_VEL_E] = t.velNedMS[1]!;
    out[base + T_OFF_VEL_D] = t.velNedMS[2]!;
    out[base + T_OFF_ACTIVE] = 1;
  }
}

export type MainToWorkerMessage =
  | {
      readonly type: 'init';
      readonly sessionId?: number;
      readonly scenarioId: ScenarioId;
      readonly seed?: number;
      readonly enableDryden?: boolean;
      readonly noisySensors?: boolean;
      readonly snapshot?: SimulationWorldSnapshot;
      readonly snapshotJson?: ArrayBuffer;
      readonly pilotCommand?: FighterPilotCommand;
      readonly gearControl?: GearControlInput;
      readonly paused?: boolean;
      readonly timeScale?: number;
    }
  | { readonly type: 'recycleBuffer'; readonly buffer: ArrayBuffer }
  | { readonly type: 'setPilotCommand'; readonly command: FighterPilotCommand }
  | { readonly type: 'setGearControl'; readonly control: GearControlInput }
  | { readonly type: 'setPaused'; readonly paused: boolean }
  | { readonly type: 'setTimeScale'; readonly timeScale: number }
  | { readonly type: 'setVisibility'; readonly hidden: boolean }
  | { readonly type: 'releaseVehicle'; readonly vehicleId?: string }
  | { readonly type: 'hotReloadFcs'; readonly code: string; readonly label?: string }
  | { readonly type: 'resetFcs' }
  | { readonly type: 'requestSnapshot' }
  | { readonly type: 'ping'; readonly id: number; readonly sentAtMs: number };

export interface RestoredSessionState {
  readonly releasedVehicleIds: readonly string[];
  readonly pilotCommand?: FighterPilotCommand;
  readonly gearControl?: GearControlInput;
}

export type WorkerToMainMessage =
  | {
      readonly type: 'ready';
      readonly sessionId?: number;
      readonly scenarioId: ScenarioId;
      readonly restoredFromSnapshot: boolean;
      readonly restoredSimTimeSec: number;
      readonly meta: ScenarioRuntimeMeta;
      readonly restoredState?: RestoredSessionState;
    }
  | { readonly type: 'telemetry'; readonly sessionId?: number; readonly buffer: ArrayBuffer }
  | {
      readonly type: 'snapshot';
      readonly sessionId?: number;
      readonly snapshot?: SimulationWorldSnapshot;
      readonly snapshotJson?: ArrayBuffer;
      readonly simTimeSec: number;
    }
  | { readonly type: 'pong'; readonly id: number; readonly sentAtMs: number; readonly workerTimeMs: number }
  | {
      readonly type: 'hotReloadResult';
      readonly sessionId?: number;
      readonly ok: boolean;
      readonly active: boolean;
      readonly label?: string;
      readonly error?: string;
      readonly line?: number;
      readonly column?: number;
      readonly compileMs: number;
    }
  | {
      readonly type: 'runtimeError';
      readonly sessionId?: number;
      readonly source: 'fcs' | 'worker';
      readonly message: string;
      readonly line?: number;
      readonly revertedToBaseline: boolean;
    }
  | {
      readonly type: 'vehicleReleased';
      readonly sessionId?: number;
      readonly vehicleId: string;
      readonly releaseTimeSec: number;
    }
  | {
      readonly type: 'statusNotice';
      readonly sessionId?: number;
      readonly level: 'info' | 'warn' | 'error';
      readonly text: string;
    };
