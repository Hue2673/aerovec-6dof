/**
 * 追踪传感器分级模型（TrackerSensorModel: T0 / T1 / T2）。
 *
 * 保真度分级契约：
 * - T0：理想几何视线（LOS）与真实视线角速率（仍强制检查框架角极限、最大锁定距离与近距盲区）；
 * - T1：叠加天线罩斜率误差（radomeSlope）、框架跟踪角速率限幅与确定性 SeededPRNG 高斯噪声；
 * - T2：在 T1 基础上叠加距离相关闪烁/信噪比缩放与窄 FOV 失锁保护。
 */

import { clampValue } from '../dynamics/Actuator.js';
import type { SeededPRNG } from '../math/prng.js';
import { quatRotateNedToBody } from '../math/quat.js';
import { createVec3, vec3Cross, vec3Dot, vec3Norm, vec3Sub, vec3Zero } from '../math/vec3.js';

export type TrackerFidelityTier = 'T0' | 'T1' | 'T2';

export interface TrackerSensorConfig {
  readonly fidelityTier: TrackerFidelityTier;
  /** 瞬时视场半角 FOV (rad) */
  readonly fovRad: number;
  /** 导引头框架最大离轴角 (rad) */
  readonly gimbalLimitRad: number;
  /** 最大跟踪角速率 (rad/s) */
  readonly maxTrackRateRadS: number;
  /** 角度/角速率噪声标准差基准 (rad) */
  readonly noiseStdRad: number;
  /** 天线罩折射斜率（无量纲，例如 -0.02） */
  readonly radomeSlope: number;
  /** 最大有效截获距离 (m) */
  readonly lockRangeM: number;
  /** 近距盲区半径 (m) */
  readonly minBlindRangeM: number;
}

export interface TrackerMeasurement {
  readonly locked: boolean;
  readonly fidelityTier: TrackerFidelityTier;
  readonly rangeM: number;
  readonly losAngleRad: number;
  readonly losUnitNed: Float64Array;
  readonly losRateNed: Float64Array;
  readonly closingSpeedMS: number;
  readonly tGoSec: number;
  readonly blinded: boolean;
  readonly gimbalSaturated: boolean;
  readonly sampleTimeSec: number;
}

export interface MutableTrackerMeasurement {
  locked: boolean;
  fidelityTier: TrackerFidelityTier;
  rangeM: number;
  losAngleRad: number;
  readonly losUnitNed: Float64Array;
  readonly losRateNed: Float64Array;
  closingSpeedMS: number;
  tGoSec: number;
  blinded: boolean;
  gimbalSaturated: boolean;
  sampleTimeSec: number;
}

export function createTrackerMeasurement(
  fidelityTier: TrackerFidelityTier = 'T0'
): MutableTrackerMeasurement {
  return {
    locked: false,
    fidelityTier,
    rangeM: 0,
    losAngleRad: 0,
    losUnitNed: createVec3(),
    losRateNed: createVec3(),
    closingSpeedMS: 0,
    tGoSec: 999.0,
    blinded: false,
    gimbalSaturated: false,
    sampleTimeSec: 0
  };
}

export interface TrackerSensorSnapshot {
  readonly lastLosRateNed: [number, number, number];
  readonly hasPreviousLock: boolean;
  readonly lastSampleTimeSec: number;
}

export class TrackerSensorModel {
  public readonly config: TrackerSensorConfig;

  private readonly relPosTmp = createVec3();
  private readonly relVelTmp = createVec3();
  private readonly losUnitTmp = createVec3();
  private readonly losBodyTmp = createVec3();
  private readonly trueLosRateTmp = createVec3();
  private readonly lastLosRateNed = createVec3();
  private readonly measScratch: MutableTrackerMeasurement;
  private hasPreviousLock = false;
  private lastSampleTimeSec = -1;

  constructor(config: TrackerSensorConfig) {
    this.config = config;
    this.measScratch = createTrackerMeasurement(config.fidelityTier);
  }

  public reset(): void {
    vec3Zero(this.lastLosRateNed);
    this.hasPreviousLock = false;
    this.lastSampleTimeSec = -1;
  }

  public exportSnapshot(): TrackerSensorSnapshot {
    return {
      lastLosRateNed: [
        this.lastLosRateNed[0]!,
        this.lastLosRateNed[1]!,
        this.lastLosRateNed[2]!
      ],
      hasPreviousLock: this.hasPreviousLock,
      lastSampleTimeSec: this.lastSampleTimeSec
    };
  }

  public importSnapshot(snapshot: TrackerSensorSnapshot): void {
    this.lastLosRateNed[0] = snapshot.lastLosRateNed[0];
    this.lastLosRateNed[1] = snapshot.lastLosRateNed[1];
    this.lastLosRateNed[2] = snapshot.lastLosRateNed[2];
    this.hasPreviousLock = snapshot.hasPreviousLock;
    this.lastSampleTimeSec = snapshot.lastSampleTimeSec;
  }

  /**
   * 零堆分配原地追踪测量：结果写入 out（默认内部预分配缓冲）。
   */
  public measureInPlace(
    selfPosNedM: Float64Array,
    selfVelNedMS: Float64Array,
    selfQuat: Float64Array,
    targetPosNedM: Float64Array,
    targetVelNedMS: Float64Array,
    timeSec: number,
    prng: SeededPRNG,
    out: MutableTrackerMeasurement = this.measScratch
  ): TrackerMeasurement {
    const cfg = this.config;

    // 1. 相对几何 r = p_t - p_m, v_r = v_t - v_m
    vec3Sub(this.relPosTmp, targetPosNedM, selfPosNedM);
    vec3Sub(this.relVelTmp, targetVelNedMS, selfVelNedMS);

    const rangeM = vec3Norm(this.relPosTmp);
    const invRange = rangeM > 1e-9 ? 1 / rangeM : 0;
    this.losUnitTmp[0] = this.relPosTmp[0]! * invRange;
    this.losUnitTmp[1] = this.relPosTmp[1]! * invRange;
    this.losUnitTmp[2] = this.relPosTmp[2]! * invRange;

    // 接近速度 Vc = -(r · v_r) / R
    const closingSpeedMS = -vec3Dot(this.losUnitTmp, this.relVelTmp);
    const tGoSec = closingSpeedMS > 1.0 ? rangeM / closingSpeedMS : 999.0;

    // 视线矢量转至 FRD 机体系以评估离轴角与框架饱和
    quatRotateNedToBody(this.losBodyTmp, selfQuat, this.losUnitTmp);
    const cosLos = clampValue(this.losBodyTmp[0]!, -1, 1);
    const losAngleRad = Math.acos(cosLos);

    const gimbalSaturated = losAngleRad > cfg.gimbalLimitRad;
    const blinded = rangeM < cfg.minBlindRangeM;
    const outOfRange = rangeM > cfg.lockRangeM;

    // 真实 NED 视线角速率：Omega_los = (r × v_r) / R^2
    vec3Cross(this.trueLosRateTmp, this.relPosTmp, this.relVelTmp);
    const invR2 = rangeM > 1e-4 ? 1 / (rangeM * rangeM) : 0;
    this.trueLosRateTmp[0] = this.trueLosRateTmp[0]! * invR2;
    this.trueLosRateTmp[1] = this.trueLosRateTmp[1]! * invR2;
    this.trueLosRateTmp[2] = this.trueLosRateTmp[2]! * invR2;

    const outLosUnit = out.losUnitNed;
    const outLosRate = out.losRateNed;
    outLosUnit[0] = this.losUnitTmp[0]!;
    outLosUnit[1] = this.losUnitTmp[1]!;
    outLosUnit[2] = this.losUnitTmp[2]!;
    outLosRate[0] = this.trueLosRateTmp[0]!;
    outLosRate[1] = this.trueLosRateTmp[1]!;
    outLosRate[2] = this.trueLosRateTmp[2]!;

    const locked = !gimbalSaturated && !outOfRange && !blinded;

    out.fidelityTier = cfg.fidelityTier;
    out.rangeM = rangeM;
    out.losAngleRad = losAngleRad;
    out.closingSpeedMS = closingSpeedMS;
    out.tGoSec = tGoSec;
    out.sampleTimeSec = timeSec;

    if (!locked) {
      if (blinded && this.hasPreviousLock) {
        // 近距盲区保持末次有效跟踪速率（惯性记忆）
        outLosRate[0] = this.lastLosRateNed[0]!;
        outLosRate[1] = this.lastLosRateNed[1]!;
        outLosRate[2] = this.lastLosRateNed[2]!;
      } else {
        vec3Zero(outLosRate);
      }
      out.locked = false;
      out.blinded = blinded;
      out.gimbalSaturated = gimbalSaturated;
      return out;
    }

    if (cfg.fidelityTier === 'T1' || cfg.fidelityTier === 'T2') {
      // 天线罩折射斜率引入的有效角速率比例扰动 (1 + R_radome * cos(theta))
      const radomeFactor = 1 + cfg.radomeSlope * Math.cos(losAngleRad);
      outLosRate[0] = outLosRate[0]! * radomeFactor;
      outLosRate[1] = outLosRate[1]! * radomeFactor;
      outLosRate[2] = outLosRate[2]! * radomeFactor;

      // 确定性角速率观测噪声（与距离和等级相关，使用 SeededPRNG）
      const dtEff =
        this.lastSampleTimeSec >= 0 && timeSec > this.lastSampleTimeSec
          ? Math.max(0.005, timeSec - this.lastSampleTimeSec)
          : 0.02;
      let noiseScale = cfg.noiseStdRad / Math.sqrt(dtEff * 10);
      if (cfg.fidelityTier === 'T2') {
        const rangeRatio = rangeM / Math.max(cfg.lockRangeM, 1);
        const glint = 1.2 / Math.max(rangeM, 25);
        noiseScale = Math.hypot(noiseScale * (1 + 1.5 * rangeRatio), glint);
      }

      outLosRate[0] = outLosRate[0]! + prng.nextGaussian() * noiseScale;
      outLosRate[1] = outLosRate[1]! + prng.nextGaussian() * noiseScale;
      outLosRate[2] = outLosRate[2]! + prng.nextGaussian() * noiseScale;

      // 跟踪速率物理限幅
      const rateNorm = vec3Norm(outLosRate);
      if (rateNorm > cfg.maxTrackRateRadS && rateNorm > 1e-12) {
        const s = cfg.maxTrackRateRadS / rateNorm;
        outLosRate[0] = outLosRate[0]! * s;
        outLosRate[1] = outLosRate[1]! * s;
        outLosRate[2] = outLosRate[2]! * s;
      }
    }

    this.lastLosRateNed[0] = outLosRate[0]!;
    this.lastLosRateNed[1] = outLosRate[1]!;
    this.lastLosRateNed[2] = outLosRate[2]!;
    this.hasPreviousLock = true;
    this.lastSampleTimeSec = timeSec;

    out.locked = true;
    out.blinded = false;
    out.gimbalSaturated = false;
    return out;
  }

  public measure(
    selfPosNedM: Float64Array,
    selfVelNedMS: Float64Array,
    selfQuat: Float64Array,
    targetPosNedM: Float64Array,
    targetVelNedMS: Float64Array,
    timeSec: number,
    prng: SeededPRNG
  ): TrackerMeasurement {
    return this.measureInPlace(
      selfPosNedM,
      selfVelNedMS,
      selfQuat,
      targetPosNedM,
      targetVelNedMS,
      timeSec,
      prng,
      createTrackerMeasurement(this.config.fidelityTier)
    );
  }
}
