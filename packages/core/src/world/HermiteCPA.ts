/**
 * 三次 Hermite 步内最近接近点（CPA）精确求解器（热路径零堆分配核心）。
 *
 * 已知单步两端相对位置 p0, p1 与相对速度 v0, v1 及步长 dt：
 * 构造归一化参数 s ∈ [0, 1] 上的唯一三次 Hermite 曲线：
 *   p(s) = c0 + c1*s + c2*s^2 + c3*s^3
 * 最小化 D(s) = ||p(s)||^2（6 次多项式），通过 16 网格初筛 + 解析导数
 * D'(s) = 2 p(s)·p'(s) 的牛顿-二分混合求根，收敛至机器精度 (< 1e-12 m)。
 */

import { createVec3 } from '../math/vec3.js';

export interface HermiteCpaResult {
  /** 相对步起点的时间偏移 tOffset ∈ [0, dt] (s) */
  readonly tOffsetSec: number;
  /** 最近接近距离 ||p_rel(tOffset)|| (m) */
  readonly distanceM: number;
  /** CPA 时刻相对位置矢量 (m) */
  readonly relativePosM: Float64Array;
  /** CPA 时刻相对速度矢量 (m/s) */
  readonly relativeVelMS: Float64Array;
}

export interface MutableHermiteCpaResult {
  tOffsetSec: number;
  distanceM: number;
  readonly relativePosM: Float64Array;
  readonly relativeVelMS: Float64Array;
}

export function createHermiteCpaResult(): MutableHermiteCpaResult {
  return {
    tOffsetSec: 0,
    distanceM: 0,
    relativePosM: createVec3(),
    relativeVelMS: createVec3()
  };
}

function evalHermiteDistSq(
  s: number,
  c0x: number,
  c0y: number,
  c0z: number,
  c1x: number,
  c1y: number,
  c1z: number,
  c2x: number,
  c2y: number,
  c2z: number,
  c3x: number,
  c3y: number,
  c3z: number
): number {
  const px = c0x + s * (c1x + s * (c2x + s * c3x));
  const py = c0y + s * (c1y + s * (c2y + s * c3y));
  const pz = c0z + s * (c1z + s * (c2z + s * c3z));
  return px * px + py * py + pz * pz;
}

function evalHermiteG(
  s: number,
  c0x: number,
  c0y: number,
  c0z: number,
  c1x: number,
  c1y: number,
  c1z: number,
  c2x: number,
  c2y: number,
  c2z: number,
  c3x: number,
  c3y: number,
  c3z: number
): number {
  const px = c0x + s * (c1x + s * (c2x + s * c3x));
  const py = c0y + s * (c1y + s * (c2y + s * c3y));
  const pz = c0z + s * (c1z + s * (c2z + s * c3z));
  const vx = c1x + s * (2 * c2x + 3 * s * c3x);
  const vy = c1y + s * (2 * c2y + 3 * s * c3y);
  const vz = c1z + s * (2 * c2z + 3 * s * c3z);
  return px * vx + py * vy + pz * vz;
}

function evalHermiteGp(
  s: number,
  c0x: number,
  c0y: number,
  c0z: number,
  c1x: number,
  c1y: number,
  c1z: number,
  c2x: number,
  c2y: number,
  c2z: number,
  c3x: number,
  c3y: number,
  c3z: number
): number {
  const px = c0x + s * (c1x + s * (c2x + s * c3x));
  const py = c0y + s * (c1y + s * (c2y + s * c3y));
  const pz = c0z + s * (c1z + s * (c2z + s * c3z));
  const vx = c1x + s * (2 * c2x + 3 * s * c3x);
  const vy = c1y + s * (2 * c2y + 3 * s * c3y);
  const vz = c1z + s * (2 * c2z + 3 * s * c3z);
  const ax = 2 * c2x + 6 * s * c3x;
  const ay = 2 * c2y + 6 * s * c3y;
  const az = 2 * c2z + 6 * s * c3z;
  return vx * vx + vy * vy + vz * vz + px * ax + py * ay + pz * az;
}

/**
 * 零堆分配原地求解单步内三次 Hermite 插值相对轨迹的精确最近接近点（CPA）。
 */
export function solveCubicHermiteCPAInPlace(
  pRel0: Float64Array,
  vRel0: Float64Array,
  pRel1: Float64Array,
  vRel1: Float64Array,
  dtSec: number,
  out: MutableHermiteCpaResult
): HermiteCpaResult {
  if (dtSec <= 0) {
    const px0 = pRel0[0]!;
    const py0 = pRel0[1]!;
    const pz0 = pRel0[2]!;
    out.tOffsetSec = 0;
    out.distanceM = Math.hypot(px0, py0, pz0);
    out.relativePosM[0] = px0;
    out.relativePosM[1] = py0;
    out.relativePosM[2] = pz0;
    out.relativeVelMS[0] = vRel0[0]!;
    out.relativeVelMS[1] = vRel0[1]!;
    out.relativeVelMS[2] = vRel0[2]!;
    return out;
  }

  // 三次 Hermite 幂基系数：p(s) = c0 + c1*s + c2*s^2 + c3*s^3, s ∈ [0, 1]
  // m0 = dt * v0, m1 = dt * v1
  const c0x = pRel0[0]!;
  const c0y = pRel0[1]!;
  const c0z = pRel0[2]!;

  const m0x = dtSec * vRel0[0]!;
  const m0y = dtSec * vRel0[1]!;
  const m0z = dtSec * vRel0[2]!;

  const m1x = dtSec * vRel1[0]!;
  const m1y = dtSec * vRel1[1]!;
  const m1z = dtSec * vRel1[2]!;

  const dx = pRel1[0]! - c0x;
  const dy = pRel1[1]! - c0y;
  const dz = pRel1[2]! - c0z;

  const c1x = m0x;
  const c1y = m0y;
  const c1z = m0z;

  const c2x = 3 * dx - 2 * m0x - m1x;
  const c2y = 3 * dy - 2 * m0y - m1y;
  const c2z = 3 * dz - 2 * m0z - m1z;

  const c3x = -2 * dx + m0x + m1x;
  const c3y = -2 * dy + m0y + m1y;
  const c3z = -2 * dz + m0z + m1z;

  // 1. 端点检查
  let bestS = 0;
  let bestDistSq = evalHermiteDistSq(0, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);
  const d1 = evalHermiteDistSq(1, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);
  if (d1 < bestDistSq) {
    bestDistSq = d1;
    bestS = 1;
  }

  // 2. 16 区间扫描 g(s) 的负-正过零点（所有局部极小值），并以牛顿-二分混合精化至 1e-14
  const SAMPLES = 16;
  let sPrev = 0;
  let gPrev = evalHermiteG(0, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);

  for (let i = 1; i <= SAMPLES; i++) {
    const sCur = i / SAMPLES;
    const gCur = evalHermiteG(sCur, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);

    if (gPrev <= 0 && gCur >= 0) {
      let lo = sPrev;
      let hi = sCur;
      let s = 0.5 * (lo + hi);
      for (let iter = 0; iter < 32; iter++) {
        const gVal = evalHermiteG(s, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);
        if (Math.abs(gVal) < 1e-15 || hi - lo < 1e-14) {
          break;
        }
        if (gVal < 0) {
          lo = s;
        } else {
          hi = s;
        }
        const gp = evalHermiteGp(s, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);
        let sNext = 0.5 * (lo + hi);
        if (gp > 1e-12) {
          const newton = s - gVal / gp;
          if (newton > lo && newton < hi) {
            sNext = newton;
          }
        }
        s = sNext;
      }

      const dSq = evalHermiteDistSq(s, c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestS = s;
      }
    }

    sPrev = sCur;
    gPrev = gCur;
  }

  const px = c0x + bestS * (c1x + bestS * (c2x + bestS * c3x));
  const py = c0y + bestS * (c1y + bestS * (c2y + bestS * c3y));
  const pz = c0z + bestS * (c1z + bestS * (c2z + bestS * c3z));

  const invDt = 1 / dtSec;
  const vx = (c1x + bestS * (2 * c2x + 3 * bestS * c3x)) * invDt;
  const vy = (c1y + bestS * (2 * c2y + 3 * bestS * c3y)) * invDt;
  const vz = (c1z + bestS * (2 * c2z + 3 * bestS * c3z)) * invDt;

  out.tOffsetSec = bestS * dtSec;
  out.distanceM = Math.sqrt(Math.max(0, bestDistSq));
  out.relativePosM[0] = px;
  out.relativePosM[1] = py;
  out.relativePosM[2] = pz;
  out.relativeVelMS[0] = vx;
  out.relativeVelMS[1] = vy;
  out.relativeVelMS[2] = vz;
  return out;
}

/**
 * 求解单步内三次 Hermite 插值相对轨迹的精确最近接近点（CPA）。
 */
export function solveCubicHermiteCPA(
  pRel0: Float64Array,
  vRel0: Float64Array,
  pRel1: Float64Array,
  vRel1: Float64Array,
  dtSec: number
): HermiteCpaResult {
  return solveCubicHermiteCPAInPlace(
    pRel0,
    vRel0,
    pRel1,
    vRel1,
    dtSec,
    createHermiteCpaResult()
  );
}
