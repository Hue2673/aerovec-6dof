/**
 * MIL-F-8785C 连续 Dryden 大气湍流成形滤波器（5 个连续状态进入 RK4）。
 *
 * 连续/离散分离契约：
 * - 连续状态向量切片（长度 5）：[x_u, x_v1, x_v2, x_w1, x_w2] 进入 RK4 积分；
 * - 离散白噪声输入 [eta_u, eta_v, eta_w] 仅在每个积分步边界由 SeededPRNG 采样并按 1/sqrt(dt) 缩放后 ZOH，
 *   严禁在 RK4 的 4 个子阶段内重新采样随机数。
 */

import type { SeededPRNG } from '../math/prng.js';

export const DRYDEN_STATE_DIM = 5;

export interface DrydenConfig {
  /** 是否启用湍流（false 时导数和输出均为 0） */
  enabled: boolean;
  /** 三轴湍流强度 sigma_u, sigma_v, sigma_w (m/s) */
  sigmaU: number;
  sigmaV: number;
  sigmaW: number;
  /** 三轴湍流尺度长度 L_u, L_v, L_w (m) */
  lengthU: number;
  lengthV: number;
  lengthW: number;
  /** 低速保护下限 V_min (m/s)，防止 V -> 0 奇点 */
  vMin: number;
}

export const DEFAULT_DRYDEN_OFF: DrydenConfig = {
  enabled: false,
  sigmaU: 0,
  sigmaV: 0,
  sigmaW: 0,
  lengthU: 533.4,
  lengthV: 533.4,
  lengthW: 533.4,
  vMin: 5.0
};

/**
 * 步边界采样的 ZOH 缩放白噪声向量（长度 3：[eta_u, eta_v, eta_w]）。
 */
export function sampleDrydenNoiseZOH(
  outNoise: Float64Array,
  prng: SeededPRNG,
  dt: number,
  enabled: boolean,
  outOff = 0
): void {
  if (!enabled || dt <= 0) {
    outNoise[outOff] = 0;
    outNoise[outOff + 1] = 0;
    outNoise[outOff + 2] = 0;
    return;
  }
  const scale = 1 / Math.sqrt(dt);
  outNoise[outOff] = prng.nextGaussian() * scale;
  outNoise[outOff + 1] = prng.nextGaussian() * scale;
  outNoise[outOff + 2] = prng.nextGaussian() * scale;
}

/**
 * 计算 Dryden 连续成形滤波器的 5 维状态导数（供 RK4 子阶段调用，零堆分配）。
 */
export function evaluateDrydenDerivative(
  outDeriv: Float64Array,
  state: Float64Array,
  zohNoise: Float64Array,
  airspeedMS: number,
  cfg: DrydenConfig,
  derivOff = 0,
  stateOff = 0,
  noiseOff = 0
): void {
  if (!cfg.enabled) {
    for (let i = 0; i < DRYDEN_STATE_DIM; i++) {
      outDeriv[derivOff + i] = 0;
    }
    return;
  }

  const V = Math.max(airspeedMS, cfg.vMin);
  const xu = state[stateOff]!;
  const xv1 = state[stateOff + 1]!;
  const xv2 = state[stateOff + 2]!;
  const xw1 = state[stateOff + 3]!;
  const xw2 = state[stateOff + 4]!;

  const etaU = zohNoise[noiseOff]!;
  const etaV = zohNoise[noiseOff + 1]!;
  const etaW = zohNoise[noiseOff + 2]!;

  const wu = V / cfg.lengthU;
  const wv = V / cfg.lengthV;
  const ww = V / cfg.lengthW;

  // Longitudinal: 1st order
  outDeriv[derivOff] = -wu * xu + cfg.sigmaU * Math.sqrt((2 * wu) / Math.PI) * etaU;

  // Lateral: 2nd order controllable canonical form
  outDeriv[derivOff + 1] = xv2;
  outDeriv[derivOff + 2] = -wv * wv * xv1 - 2 * wv * xv2 + etaV;

  // Vertical: 2nd order controllable canonical form
  outDeriv[derivOff + 3] = xw2;
  outDeriv[derivOff + 4] = -ww * ww * xw1 - 2 * ww * xw2 + etaW;
}

/**
 * 由 Dryden 连续状态计算当前机体系湍流阵风速度 [u_g, v_g, w_g] (m/s)，原地写入 outGust。
 */
export function evaluateDrydenGustBody(
  outGust: Float64Array,
  state: Float64Array,
  airspeedMS: number,
  cfg: DrydenConfig,
  outOff = 0,
  stateOff = 0
): void {
  if (!cfg.enabled) {
    outGust[outOff] = 0;
    outGust[outOff + 1] = 0;
    outGust[outOff + 2] = 0;
    return;
  }

  const V = Math.max(airspeedMS, cfg.vMin);
  const xu = state[stateOff]!;
  const xv1 = state[stateOff + 1]!;
  const xv2 = state[stateOff + 2]!;
  const xw1 = state[stateOff + 3]!;
  const xw2 = state[stateOff + 4]!;

  const wv = V / cfg.lengthV;
  const ww = V / cfg.lengthW;
  const sqrt3 = Math.sqrt(3);

  outGust[outOff] = xu;
  outGust[outOff + 1] =
    cfg.sigmaV * Math.sqrt(cfg.lengthV / (Math.PI * V)) * (wv * wv * xv1 + sqrt3 * wv * xv2);
  outGust[outOff + 2] =
    cfg.sigmaW * Math.sqrt(cfg.lengthW / (Math.PI * V)) * (ww * ww * xw1 + sqrt3 * ww * xw2);
}
