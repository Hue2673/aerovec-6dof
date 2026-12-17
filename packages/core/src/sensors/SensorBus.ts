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
import { createVec3, vec3Cross, vec3Sub } from '../math/vec3.js';

export interface SensorMetadata {
  readonly isNoisy: boolean;
  readonly delaySec: number;
  readonly sampleTimeSec: number;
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
  private readonly dummyCrossTmp = createVec3();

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

  public sample(input: SensorBusInput): SensorSample {
    // 1. 相对质心杆臂 r_imu = p_imu_struct - r_cg
    vec3Sub(this.rArmTmp, this.imuPosStructM, input.cgM);
    // 避免未使用导入告警
    void vec3Cross;
    void this.dummyCrossTmp;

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
      slot.imuAccel.set(this.rawImuTmp);
      slot.cgAccel.set(input.accelCgBodyMS2);
      slot.omega.set(input.omegaBodyRadS);
      slot.alphaRad = input.alphaRad;
      slot.betaRad = input.betaRad;
      slot.airspeedMS = input.airspeedMS;
      slot.altitudeM = input.altitudeM;
    }

    slot.mach = input.mach;
    slot.dynamicPressurePa = input.dynamicPressurePa;
    slot.nzG = -slot.cgAccel[2]! / ISA_G0;
    slot.imuNzG = -slot.imuAccel[2]! / ISA_G0;
    slot.quat.set(input.quat);
    slot.posNed.set(input.posNedM);
    slot.velNed.set(input.velNedMS);

    // 3. 按 delaySec 从环形队列选取最接近 (timeSec - delaySec) 的已延迟样本
    let chosen = slot;
    if (this.delaySec > 0 && this.ringCount > 1) {
      const targetTime = input.timeSec - this.delaySec;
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

    return {
      metadata: {
        isNoisy: this.noisy,
        delaySec: this.delaySec,
        sampleTimeSec: input.timeSec
      },
      imuAccelBodyMS2: new Float64Array(chosen.imuAccel),
      accelCgBodyMS2: new Float64Array(chosen.cgAccel),
      omegaBodyRadS: new Float64Array(chosen.omega),
      airspeedMS: chosen.airspeedMS,
      alphaRad: chosen.alphaRad,
      betaRad: chosen.betaRad,
      mach: chosen.mach,
      altitudeM: chosen.altitudeM,
      dynamicPressurePa: chosen.dynamicPressurePa,
      nzG: chosen.nzG,
      imuNzG: chosen.imuNzG,
      quat: new Float64Array(chosen.quat),
      posNedM: new Float64Array(chosen.posNed),
      velNedMS: new Float64Array(chosen.velNed)
    };
  }
}
