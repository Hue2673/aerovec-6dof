/**
 * 起落架与松弛长度轮胎公共类型定义（SI + FRD 机体系 + NED 世界系，热路径零堆分配）。
 */

import type { SixDofLoads } from '../dynamics/SixDofBody.js';
import { createVec3, vec3Add, vec3Zero } from '../math/vec3.js';

/**
 * 每条起落架轮胎在 RK4 连续状态向量中占用的状态维数：
 *   [+0] sigmaX   纵向松弛长度滑移态（无量纲）
 *   [+1] sigmaY   侧向松弛长度滑移态（无量纲等效侧偏正切）
 *   [+2] bristleX 纵向低速刷毛静摩擦微变形 (m)
 *   [+3] bristleY 侧向低速刷毛静摩擦微变形 (m)
 */
export const TIRE_CONTINUOUS_STATE_DIM = 4;

/**
 * 离散起落架控制指令（在 200Hz 步边界更新，子步内严格 ZOH）。
 */
export interface GearControlInput {
  /** 起落架是否放下（false 时收起，忽略触地载荷） */
  readonly deployed: boolean;
  /** 前轮转向归一化指令 [-1, +1]（正值向右转，乘以支柱 maxSteerAngleRad） */
  readonly noseSteerCmd: number;
  /** 左主轮刹车指令 [0, 1] */
  readonly leftBrakeCmd: number;
  /** 右主轮刹车指令 [0, 1] */
  readonly rightBrakeCmd: number;
}

export function createDefaultGearControl(overrides?: Partial<GearControlInput>): GearControlInput {
  return {
    deployed: overrides?.deployed ?? true,
    noseSteerCmd: overrides?.noseSteerCmd ?? 0,
    leftBrakeCmd: overrides?.leftBrakeCmd ?? 0,
    rightBrakeCmd: overrides?.rightBrakeCmd ?? 0
  };
}

/**
 * 单条支柱实时遥测与受力工作区（构造时预分配，原地更新）。
 */
export interface StrutEvalSnapshot {
  readonly id: string;
  /** 当前是否触地 */
  inContact: boolean;
  /** 当前支柱实际压缩行程 s in [0, maxStrokeM] (m) */
  strokeM: number;
  /** 几何需求压缩量（若 > maxStrokeM 表示打底超行程）(m) */
  geometricCompressionM: number;
  /** 超行程穿地深度 max(0, (s_geo - maxStrokeM) * d_z) (m) */
  penetrationM: number;
  /** 支柱压缩速度 s_dot (m/s)，正值压缩，负值回弹 */
  strokeRateMs: number;
  /** 地面法向支持力 F_N >= 0 (N) */
  normalForceN: number;
  /** 轮胎纵向力（轮系前向为正，N） */
  tireLongForceN: number;
  /** 轮胎侧向力（轮系右向为正，N） */
  tireLatForceN: number;
  /** 轮系接触点纵向水平速度 v_x (m/s) */
  wheelVelLongMs: number;
  /** 轮系接触点侧向水平速度 v_y (m/s) */
  wheelVelLatMs: number;
  /** 当前实际转向角 (rad) */
  steerAngleRad: number;
  /** 当前实际刹车指令 [0, 1] */
  brakeApplied: number;
  /** 该支柱在 NED 世界系下的接触点坐标 (m) */
  readonly contactPointNedM: Float64Array;
  /** 该支柱作用在机体上的合力（FRD 机体系，N） */
  readonly forceBodyN: Float64Array;
}

export function createStrutEvalSnapshot(id: string): StrutEvalSnapshot {
  return {
    id,
    inContact: false,
    strokeM: 0,
    geometricCompressionM: 0,
    penetrationM: 0,
    strokeRateMs: 0,
    normalForceN: 0,
    tireLongForceN: 0,
    tireLatForceN: 0,
    wheelVelLongMs: 0,
    wheelVelLatMs: 0,
    steerAngleRad: 0,
    brakeApplied: 0,
    contactPointNedM: createVec3(),
    forceBodyN: createVec3()
  };
}

/**
 * 完整起落架系统载荷输出工作区（构造时预分配，原地写入）。
 */
export interface LandingGearOutput {
  /** 起落架总合力 F_gear（FRD 机体系，N） */
  readonly forceBodyN: Float64Array;
  /** 起落架绕瞬时质心合力矩 M_cg,gear（FRD 机体系，N*m） */
  readonly momentCgNm: Float64Array;
  /** 接地支柱数量 */
  contactCount: number;
  /** 全部支柱中最大行程占比 max(s / s_max) */
  maxStrokeRatio: number;
  /** 全部支柱中最大穿地深度 (m) */
  maxPenetrationM: number;
  /** 全部支柱总法向支持力 (N) */
  totalNormalForceN: number;
  /** 各支柱明细快照 */
  readonly struts: readonly StrutEvalSnapshot[];
}

export function createLandingGearOutput(strutIds: readonly string[]): LandingGearOutput {
  return {
    forceBodyN: createVec3(),
    momentCgNm: createVec3(),
    contactCount: 0,
    maxStrokeRatio: 0,
    maxPenetrationM: 0,
    totalNormalForceN: 0,
    struts: strutIds.map((id) => createStrutEvalSnapshot(id))
  };
}

export function clearLandingGearOutput(out: LandingGearOutput): void {
  vec3Zero(out.forceBodyN);
  vec3Zero(out.momentCgNm);
  out.contactCount = 0;
  out.maxStrokeRatio = 0;
  out.maxPenetrationM = 0;
  out.totalNormalForceN = 0;
  for (let i = 0; i < out.struts.length; i++) {
    const s = out.struts[i]!;
    s.inContact = false;
    s.strokeM = 0;
    s.geometricCompressionM = 0;
    s.penetrationM = 0;
    s.strokeRateMs = 0;
    s.normalForceN = 0;
    s.tireLongForceN = 0;
    s.tireLatForceN = 0;
    s.wheelVelLongMs = 0;
    s.wheelVelLatMs = 0;
    s.steerAngleRad = 0;
    s.brakeApplied = 0;
    vec3Zero(s.contactPointNedM);
    vec3Zero(s.forceBodyN);
  }
}

/**
 * 将起落架合力与力矩原地累加至 SixDofLoads。
 */
export function accumulateGearToSixDofLoads(gear: LandingGearOutput, loads: SixDofLoads): void {
  vec3Add(loads.forceBodyN, loads.forceBodyN, gear.forceBodyN);
  vec3Add(loads.momentCgNm, loads.momentCgNm, gear.momentCgNm);
}
