/**
 * 偏心 IMU 与离散传感器总线（SensorBus）。
 *
 * 物理规范：
 * 1. 偏心 IMU 真实比力/加速度合成：
 *      a_imu = a_cg + omega_dot × r_imu + omega × (omega × r_imu)
 *    其中 r_imu = p_imu - r_cg 为 IMU 相对瞬时质心的 FRD 位置矢量 (m)。
 * 2. 离散采样边界更新，强制使用 SeededPRNG（禁用 Math.random），
 *    并显式标注真值/带噪、延迟时间与采样时间戳元数据，支持可选延迟队列。
 */

import { ISA_G0 } from '../atmosphere/ISA1976.js';
import { SeededPRNG } from '../math/prng.js';
import { createVec3, vec3Sub } from '../math/vec3.js';

export interface SensorMetadata {
  readonly isNoisy: boolean;
  readonly delaySec: number;
  readonly sampleTimeSec: number;
}

export interface MutableSensorMetadata {
  isNoisy: boolean;
  delaySec: number;
  sampleTimeSec: number;
}

export interface SensorBusConfig {
  /** IMU 在结构基准 FRD 下的安装坐标 [x, y, z] (m) */
  readonly imuPositionM: readonly [number, number, number];
  /** 传感器链路延迟 (s)，默认 0 */
  readonly delaySec?: number;
  /** 是否注入确定性高斯测量噪声，默认 false */
  readonly noisy?: boolean;
  /** 确定性 PRNG 种子，默认 1337 */
  readonly seed?: number;
  /** 可选各通道噪声标准差（SI） */
  readonly accelNoiseStdMS2?: number;
  readonly gyroNoiseStdRadS?: number;
  readonly alphaNoiseStdRad?: number;
  readonly betaNoiseStdRad?: number;
  readonly airspeedNoiseStdMS?: number;
  readonly altitudeNoiseStdM?: number;
}

export interface SensorBusInput {
  readonly timeSec: number;
  /** 瞬时质心处非重力比力或机体系加速度 [ax, ay, az] (m/s^2) */
  readonly accelCgBodyMS2: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly omegaDotBodyRadS2: Float64Array;
  readonly cgM: Float64Array;
  readonly airspeedMS: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly dynamicPressurePa: number;
  readonly quat: Float64Array;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
}

export interface SensorSample {
  readonly metadata: SensorMetadata;
  readonly imuAccelBodyMS2: Float64Array;
  readonly accelCgBodyMS2: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly airspeedMS: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly dynamicPressurePa: number;
  readonly nzG: number;
  readonly imuNzG: number;
  readonly quat: Float64Array;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
}

export interface MutableSensorSample {
  readonly metadata: MutableSensorMetadata;
  readonly imuAccelBodyMS2: Float64Array;
  readonly accelCgBodyMS2: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  airspeedMS: number;
  alphaRad: number;
  betaRad: number;
  mach: number;
  altitudeM: number;
  dynamicPressurePa: number;
  nzG: number;
  imuNzG: number;
  readonly quat: Float64Array;
  readonly posNedM: Float64Array;
  readonly velNedMS: Float64Array;
}

export function createSensorSample(): MutableSensorSample {
  return {
    metadata: {
      isNoisy: false,
      delaySec: 0,
      sampleTimeSec: 0
    },
    imuAccelBodyMS2: createVec3(),
    accelCgBodyMS2: createVec3(),
    omegaBodyRadS: createVec3(),
    airspeedMS: 0,
    alphaRad: 0,
    betaRad: 0,
    mach: 0,
    altitudeM: 0,
    dynamicPressurePa: 0,
    nzG: 1,
    imuNzG: 1,
    quat: new Float64Array([1, 0, 0, 0]),
    posNedM: createVec3(),
    velNedMS: createVec3()
  };
}

export interface SensorBusBufferedRecordSnapshot {
  readonly valid: boolean;
  readonly timeSec: number;
  readonly imuAccel: [number, number, number];
  readonly cgAccel: [number, number, number];
  readonly omega: [number, number, number];
  readonly quat: [number, number, number, number];
  readonly posNed: [number, number, number];
  readonly velNed: [number, number, number];
  readonly airspeedMS: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly mach: number;
  readonly altitudeM: number;
  readonly dynamicPressurePa: number;
  readonly nzG: number;
  readonly imuNzG: number;
}

export interface SensorBusSnapshot {
  readonly prng: {
    readonly state: number;
    readonly hasSpareGaussian: boolean;
    readonly spareGaussian: number;
  };
  readonly ringHead: number;
  readonly ringCount: number;
  readonly ring: readonly SensorBusBufferedRecordSnapshot[];
}

/**
 * 纯函数（零堆分配）：计算偏心 IMU 处的机体系加速度/比力：
 *   a_imu = a_cg + omegaDot × r_imu + omega × (omega × r_imu)
 */
export function computeEccentricImuAcceleration(
  accelCgBodyMS2: Float64Array,
  omegaBodyRadS: Float64Array,
  omegaDotBodyRadS2: Float64Array,
  rImuFromCgM: Float64Array,
  outImuAccelMS2: Float64Array
): Float64Array {
  const ox = omegaBodyRadS[0]!;
  const oy = omegaBodyRadS[1]!;
  const oz = omegaBodyRadS[2]!;

  const odx = omegaDotBodyRadS2[0]!;
  const ody = omegaDotBodyRadS2[1]!;
  const odz = omegaDotBodyRadS2[2]!;

  const rx = rImuFromCgM[0]!;
  const ry = rImuFromCgM[1]!;
  const rz = rImuFromCgM[2]!;

  // omega × r
  const wxrX = oy * rz - oz * ry;
  const wxrY = oz * rx - ox * rz;
  const wxrZ = ox * ry - oy * rx;

  // omega × (omega × r)
  const wXwxrX = oy * wxrZ - oz * wxrY;
  const wXwxrY = oz * wxrX - ox * wxrZ;
  const wXwxrZ = ox * wxrY - oy * wxrX;

  // omegaDot × r
  const odXrX = ody * rz - odz * ry;
  const odXrY = odz * rx - odx * rz;
  const odXrZ = odx * ry - ody * rx;

  outImuAccelMS2[0] = accelCgBodyMS2[0]! + odXrX + wXwxrX;
  outImuAccelMS2[1] = accelCgBodyMS2[1]! + odXrY + wXwxrY;
  outImuAccelMS2[2] = accelCgBodyMS2[2]! + odXrZ + wXwxrZ;
  return outImuAccelMS2;
}

interface BufferedRecord {
  valid: boolean;
  timeSec: number;
  readonly imuAccel: Float64Array;
  readonly cgAccel: Float64Array;
  readonly omega: Float64Array;
  readonly quat: Float64Array;
  readonly posNed: Float64Array;
  readonly velNed: Float64Array;
  airspeedMS: number;
  alphaRad: number;
  betaRad: number;
  mach: number;
  altitudeM: number;
  dynamicPressurePa: number;
  nzG: number;
  imuNzG: number;
}

const DELAY_RING_CAPACITY = 32;

function createBufferedRecord(): BufferedRecord {
  return {
    valid: false,
    timeSec: 0,
    imuAccel: createVec3(),
    cgAccel: createVec3(),
    omega: createVec3(),
    quat: new Float64Array([1, 0, 0, 0]),
    posNed: createVec3(),
    velNed: createVec3(),
    airspeedMS: 0,
    alphaRad: 0,
    betaRad: 0,
    mach: 0,
    altitudeM: 0,
    dynamicPressurePa: 0,
    nzG: 1,
    imuNzG: 1
  };
}

/**
 * 离散传感器总线：支持偏心 IMU 杆臂解算、确定性噪声注入与可配置采样延迟队列。
 */
export class SensorBus {
  private readonly imuPosStructM: Float64Array;
  private readonly delaySec: number;
  private readonly noisy: boolean;
  private readonly prng: SeededPRNG;
  private readonly accelNoiseStdMS2: number;
  private readonly gyroNoiseStdRadS: number;
  private readonly alphaNoiseStdRad: number;
  private readonly betaNoiseStdRad: number;
  private readonly airspeedNoiseStdMS: number;
  private readonly altitudeNoiseStdM: number;

  private readonly ring: BufferedRecord[] = [];
  private ringHead = 0;
  private ringCount = 0;

  // 热路径预分配临时缓冲
  private readonly rArmTmp = createVec3();
  private readonly rawImuTmp = createVec3();
  private readonly sampleScratch: MutableSensorSample = createSensorSample();

  constructor(config: SensorBusConfig) {
    this.imuPosStructM = createVec3(
      config.imuPositionM[0],
      config.imuPositionM[1],
      config.imuPositionM[2]
    );
    this.delaySec = Math.max(0, config.delaySec ?? 0);
    this.noisy = config.noisy ?? false;
    this.prng = new SeededPRNG(config.seed ?? 1337);
    this.accelNoiseStdMS2 = config.accelNoiseStdMS2 ?? 0.08;
    this.gyroNoiseStdRadS = config.gyroNoiseStdRadS ?? 0.0015;
    this.alphaNoiseStdRad = config.alphaNoiseStdRad ?? 0.0012;
    this.betaNoiseStdRad = config.betaNoiseStdRad ?? 0.0012;
    this.airspeedNoiseStdMS = config.airspeedNoiseStdMS ?? 0.25;
    this.altitudeNoiseStdM = config.altitudeNoiseStdM ?? 0.8;

    for (let i = 0; i < DELAY_RING_CAPACITY; i++) {
      this.ring.push(createBufferedRecord());
    }
  }

  public exportSnapshot(): SensorBusSnapshot {
    const ringSnap: SensorBusBufferedRecordSnapshot[] = [];
    if (this.ringCount > 0) {
      if (this.delaySec === 0) {
        // 零延迟模式仅需持久化最新 1 槽（与 32 槽快照在恢复及后续推演中逐位等价，可减少 ~90% 快照体积）
        const latestIdx = (this.ringHead - 1 + DELAY_RING_CAPACITY) % DELAY_RING_CAPACITY;
        const r = this.ring[latestIdx]!;
        if (r.valid) {
          ringSnap.push({
            valid: r.valid,
            timeSec: r.timeSec,
            imuAccel: [r.imuAccel[0]!, r.imuAccel[1]!, r.imuAccel[2]!],
            cgAccel: [r.cgAccel[0]!, r.cgAccel[1]!, r.cgAccel[2]!],
            omega: [r.omega[0]!, r.omega[1]!, r.omega[2]!],
            quat: [r.quat[0]!, r.quat[1]!, r.quat[2]!, r.quat[3]!],
            posNed: [r.posNed[0]!, r.posNed[1]!, r.posNed[2]!],
            velNed: [r.velNed[0]!, r.velNed[1]!, r.velNed[2]!],
            airspeedMS: r.airspeedMS,
            alphaRad: r.alphaRad,
            betaRad: r.betaRad,
            mach: r.mach,
            altitudeM: r.altitudeM,
            dynamicPressurePa: r.dynamicPressurePa,
            nzG: r.nzG,
            imuNzG: r.imuNzG
          });
        }
        return {
          prng: this.prng.getState(),
          ringHead: ringSnap.length % DELAY_RING_CAPACITY,
          ringCount: ringSnap.length,
          ring: ringSnap
        };
      }

      // 延迟模式按时间先后顺序仅导出有效槽位
      const startIdx = (this.ringHead - this.ringCount + DELAY_RING_CAPACITY) % DELAY_RING_CAPACITY;
      for (let i = 0; i < this.ringCount; i++) {
        const r = this.ring[(startIdx + i) % DELAY_RING_CAPACITY]!;
        ringSnap.push({
          valid: r.valid,
          timeSec: r.timeSec,
          imuAccel: [r.imuAccel[0]!, r.imuAccel[1]!, r.imuAccel[2]!],
          cgAccel: [r.cgAccel[0]!, r.cgAccel[1]!, r.cgAccel[2]!],
          omega: [r.omega[0]!, r.omega[1]!, r.omega[2]!],
          quat: [r.quat[0]!, r.quat[1]!, r.quat[2]!, r.quat[3]!],
          posNed: [r.posNed[0]!, r.posNed[1]!, r.posNed[2]!],
          velNed: [r.velNed[0]!, r.velNed[1]!, r.velNed[2]!],
          airspeedMS: r.airspeedMS,
          alphaRad: r.alphaRad,
          betaRad: r.betaRad,
          mach: r.mach,
          altitudeM: r.altitudeM,
          dynamicPressurePa: r.dynamicPressurePa,
          nzG: r.nzG,
          imuNzG: r.imuNzG
        });
      }
      return {
        prng: this.prng.getState(),
        ringHead: ringSnap.length % DELAY_RING_CAPACITY,
        ringCount: ringSnap.length,
        ring: ringSnap
      };
    }

    return {
      prng: this.prng.getState(),
      ringHead: 0,
      ringCount: 0,
      ring: ringSnap
    };
  }

  public importSnapshot(snapshot: SensorBusSnapshot): void {
    if (snapshot.ring.length > this.ring.length) {
      throw new Error(
        `SensorBus ring capacity exceeded: max ${this.ring.length}, got ${snapshot.ring.length}`
      );
    }
    if (snapshot.ringCount < 0 || snapshot.ringCount > this.ring.length) {
      throw new Error(
        `SensorBus ringCount out of bounds: expected [0, ${this.ring.length}], got ${snapshot.ringCount}`
      );
    }
    this.prng.setState(snapshot.prng);
    const len = snapshot.ring.length;
    this.ringHead = ((snapshot.ringHead % DELAY_RING_CAPACITY) + DELAY_RING_CAPACITY) % DELAY_RING_CAPACITY;
    this.ringCount = snapshot.ringCount;
    for (let i = 0; i < this.ring.length; i++) {
      const dst = this.ring[i]!;
      if (i < len) {
        const src = snapshot.ring[i]!;
        dst.valid = src.valid;
        dst.timeSec = src.timeSec;
        dst.imuAccel[0] = src.imuAccel[0];
        dst.imuAccel[1] = src.imuAccel[1];
        dst.imuAccel[2] = src.imuAccel[2];
        dst.cgAccel[0] = src.cgAccel[0];
        dst.cgAccel[1] = src.cgAccel[1];
        dst.cgAccel[2] = src.cgAccel[2];
        dst.omega[0] = src.omega[0];
        dst.omega[1] = src.omega[1];
        dst.omega[2] = src.omega[2];
        dst.quat[0] = src.quat[0];
        dst.quat[1] = src.quat[1];
        dst.quat[2] = src.quat[2];
        dst.quat[3] = src.quat[3];
        dst.posNed[0] = src.posNed[0];
        dst.posNed[1] = src.posNed[1];
        dst.posNed[2] = src.posNed[2];
        dst.velNed[0] = src.velNed[0];
        dst.velNed[1] = src.velNed[1];
        dst.velNed[2] = src.velNed[2];
        dst.airspeedMS = src.airspeedMS;
        dst.alphaRad = src.alphaRad;
        dst.betaRad = src.betaRad;
        dst.mach = src.mach;
        dst.altitudeM = src.altitudeM;
        dst.dynamicPressurePa = src.dynamicPressurePa;
        dst.nzG = src.nzG;
        dst.imuNzG = src.imuNzG;
      } else {
        dst.valid = false;
        dst.timeSec = 0;
      }
    }
  }

  private writeDelayedSampleFromRing(
    sampleTimeSec: number,
    latestSlot: BufferedRecord,
    out: MutableSensorSample
  ): SensorSample {
    let chosen = latestSlot;
    if (this.delaySec > 0 && this.ringCount > 1) {
      const targetTime = sampleTimeSec - this.delaySec;
      let bestDiff = Infinity;
      for (let i = 0; i < this.ringCount; i++) {
        const idx = (this.ringHead - 1 - i + DELAY_RING_CAPACITY) % DELAY_RING_CAPACITY;
        const rec = this.ring[idx]!;
        if (!rec.valid) continue;
        if (rec.timeSec <= targetTime + 1e-12) {
          chosen = rec;
          break;
        }
        const diff = Math.abs(rec.timeSec - targetTime);
        if (diff < bestDiff) {
          bestDiff = diff;
          chosen = rec;
        }
      }
    }

    out.metadata.isNoisy = this.noisy;
    out.metadata.delaySec = this.delaySec;
    out.metadata.sampleTimeSec = sampleTimeSec;
    out.imuAccelBodyMS2[0] = chosen.imuAccel[0]!;
    out.imuAccelBodyMS2[1] = chosen.imuAccel[1]!;
    out.imuAccelBodyMS2[2] = chosen.imuAccel[2]!;
    out.accelCgBodyMS2[0] = chosen.cgAccel[0]!;
    out.accelCgBodyMS2[1] = chosen.cgAccel[1]!;
    out.accelCgBodyMS2[2] = chosen.cgAccel[2]!;
    out.omegaBodyRadS[0] = chosen.omega[0]!;
    out.omegaBodyRadS[1] = chosen.omega[1]!;
    out.omegaBodyRadS[2] = chosen.omega[2]!;
    out.airspeedMS = chosen.airspeedMS;
    out.alphaRad = chosen.alphaRad;
    out.betaRad = chosen.betaRad;
    out.mach = chosen.mach;
    out.altitudeM = chosen.altitudeM;
    out.dynamicPressurePa = chosen.dynamicPressurePa;
    out.nzG = chosen.nzG;
    out.imuNzG = chosen.imuNzG;
    out.quat[0] = chosen.quat[0]!;
    out.quat[1] = chosen.quat[1]!;
    out.quat[2] = chosen.quat[2]!;
    out.quat[3] = chosen.quat[3]!;
    out.posNedM[0] = chosen.posNed[0]!;
    out.posNedM[1] = chosen.posNed[1]!;
    out.posNedM[2] = chosen.posNed[2]!;
    out.velNedMS[0] = chosen.velNed[0]!;
    out.velNedMS[1] = chosen.velNed[1]!;
    out.velNedMS[2] = chosen.velNed[2]!;
    return out;
  }

  /**
   * 零堆分配只读刷新：从当前环形队列重建最近一次 sampleInPlace 对应的延迟样本并原地写入 out。
   * 用于 importSnapshot 后立即同步外部 sensorSampleScratch（不推进 PRNG、不写入队列）。
   */
  public readLastSampleInPlace(out: MutableSensorSample = this.sampleScratch): boolean {
    if (this.ringCount <= 0) {
      out.metadata.isNoisy = this.noisy;
      out.metadata.delaySec = this.delaySec;
      out.metadata.sampleTimeSec = 0;
      out.imuAccelBodyMS2[0] = 0;
      out.imuAccelBodyMS2[1] = 0;
      out.imuAccelBodyMS2[2] = 0;
      out.accelCgBodyMS2[0] = 0;
      out.accelCgBodyMS2[1] = 0;
      out.accelCgBodyMS2[2] = 0;
      out.omegaBodyRadS[0] = 0;
      out.omegaBodyRadS[1] = 0;
      out.omegaBodyRadS[2] = 0;
      out.airspeedMS = 0;
      out.alphaRad = 0;
      out.betaRad = 0;
      out.mach = 0;
      out.altitudeM = 0;
      out.dynamicPressurePa = 0;
      out.nzG = 1;
      out.imuNzG = 1;
      out.quat[0] = 1;
      out.quat[1] = 0;
      out.quat[2] = 0;
      out.quat[3] = 0;
      out.posNedM[0] = 0;
      out.posNedM[1] = 0;
      out.posNedM[2] = 0;
      out.velNedMS[0] = 0;
      out.velNedMS[1] = 0;
      out.velNedMS[2] = 0;
      return false;
    }
    const latestIdx = (this.ringHead - 1 + DELAY_RING_CAPACITY) % DELAY_RING_CAPACITY;
    const latest = this.ring[latestIdx]!;
    if (!latest.valid) {
      return false;
    }
    this.writeDelayedSampleFromRing(latest.timeSec, latest, out);
    return true;
  }

  /**
   * 零堆分配原地采样：将当前/延迟测量结果写入预分配缓冲区（默认写入内部缓冲）。
   */
  public sampleInPlace(
    input: SensorBusInput,
    out: MutableSensorSample = this.sampleScratch
  ): SensorSample {
    // 1. 相对质心杆臂 r_imu = p_imu_struct - r_cg
    vec3Sub(this.rArmTmp, this.imuPosStructM, input.cgM);

    computeEccentricImuAcceleration(
      input.accelCgBodyMS2,
      input.omegaBodyRadS,
      input.omegaDotBodyRadS2,
      this.rArmTmp,
      this.rawImuTmp
    );

    // 2. 写入环形队列槽位（含可选确定性噪声）
    const slot = this.ring[this.ringHead]!;
    this.ringHead = (this.ringHead + 1) % DELAY_RING_CAPACITY;
    if (this.ringCount < DELAY_RING_CAPACITY) {
      this.ringCount++;
    }

    slot.valid = true;
    slot.timeSec = input.timeSec;

    if (this.noisy) {
      const nAx = this.prng.nextGaussian() * this.accelNoiseStdMS2;
      const nAy = this.prng.nextGaussian() * this.accelNoiseStdMS2;
      const nAz = this.prng.nextGaussian() * this.accelNoiseStdMS2;
      slot.imuAccel[0] = this.rawImuTmp[0]! + nAx;
      slot.imuAccel[1] = this.rawImuTmp[1]! + nAy;
      slot.imuAccel[2] = this.rawImuTmp[2]! + nAz;
      slot.cgAccel[0] = input.accelCgBodyMS2[0]! + nAx;
      slot.cgAccel[1] = input.accelCgBodyMS2[1]! + nAy;
      slot.cgAccel[2] = input.accelCgBodyMS2[2]! + nAz;

      slot.omega[0] = input.omegaBodyRadS[0]! + this.prng.nextGaussian() * this.gyroNoiseStdRadS;
      slot.omega[1] = input.omegaBodyRadS[1]! + this.prng.nextGaussian() * this.gyroNoiseStdRadS;
      slot.omega[2] = input.omegaBodyRadS[2]! + this.prng.nextGaussian() * this.gyroNoiseStdRadS;

      slot.alphaRad = input.alphaRad + this.prng.nextGaussian() * this.alphaNoiseStdRad;
      slot.betaRad = input.betaRad + this.prng.nextGaussian() * this.betaNoiseStdRad;
      slot.airspeedMS = Math.max(
        0,
        input.airspeedMS + this.prng.nextGaussian() * this.airspeedNoiseStdMS
      );
      slot.altitudeM = input.altitudeM + this.prng.nextGaussian() * this.altitudeNoiseStdM;
    } else {
      slot.imuAccel[0] = this.rawImuTmp[0]!;
      slot.imuAccel[1] = this.rawImuTmp[1]!;
      slot.imuAccel[2] = this.rawImuTmp[2]!;
      slot.cgAccel[0] = input.accelCgBodyMS2[0]!;
      slot.cgAccel[1] = input.accelCgBodyMS2[1]!;
      slot.cgAccel[2] = input.accelCgBodyMS2[2]!;
      slot.omega[0] = input.omegaBodyRadS[0]!;
      slot.omega[1] = input.omegaBodyRadS[1]!;
      slot.omega[2] = input.omegaBodyRadS[2]!;
      slot.alphaRad = input.alphaRad;
      slot.betaRad = input.betaRad;
      slot.airspeedMS = input.airspeedMS;
      slot.altitudeM = input.altitudeM;
    }

    slot.mach = input.mach;
    slot.dynamicPressurePa = input.dynamicPressurePa;
    slot.nzG = -slot.cgAccel[2]! / ISA_G0;
    slot.imuNzG = -slot.imuAccel[2]! / ISA_G0;
    slot.quat[0] = input.quat[0]!;
    slot.quat[1] = input.quat[1]!;
    slot.quat[2] = input.quat[2]!;
    slot.quat[3] = input.quat[3]!;
    slot.posNed[0] = input.posNedM[0]!;
    slot.posNed[1] = input.posNedM[1]!;
    slot.posNed[2] = input.posNedM[2]!;
    slot.velNed[0] = input.velNedMS[0]!;
    slot.velNed[1] = input.velNedMS[1]!;
    slot.velNed[2] = input.velNedMS[2]!;

    // 3. 按 delaySec 从环形队列选取最接近 (timeSec - delaySec) 的已延迟样本
    return this.writeDelayedSampleFromRing(input.timeSec, slot, out);
  }

  public sample(input: SensorBusInput): SensorSample {
    return this.sampleInPlace(input, createSensorSample());
  }
}
