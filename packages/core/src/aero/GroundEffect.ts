/**
 * McCormick 地面效应模块（仅作用于诱导阻力 ΔCD_IGE 与下洗低头力矩 ΔCm_IGE）。
 *
 * 严格对齐实施计划 4.3 节公式：
 *   eta = max(h / b, etaMin)
 *   若 eta < 1.0：
 *     K_IGE = (16 * eta)^2 / (1 + (16 * eta)^2)
 *     ΔCD_IGE = -w_attach(alpha) * (1 - K_IGE) * CL^2 / (π * e * AR)
 *     ΔCm_IGE = -w_attach(alpha) * k_downwash * (1 - K_IGE) * CL
 *   其中 w_attach(alpha) ∈ [0, 1] 为平滑附着流权重（失速后平滑退至 0）。
 */

import { smoothstep01 } from '../math/interp.js';

export interface GroundEffectConfig {
  readonly enabled: boolean;
  /** 奥斯瓦尔德效率因子 e */
  readonly oswaldE: number;
  /** 机翼展弦比 AR */
  readonly aspectRatio: number;
  /** 下洗低头力矩系数 k_downwash >= 0 */
  readonly kDownwash: number;
  /** 离地比下限 etaMin（对应主轮接地时真实机翼高度比） */
  readonly etaMin: number;
  /** 附着流开始退化迎角（rad，默认 14°） */
  readonly alphaAttachFullRad?: number;
  /** 附着流完全分离迎角（rad，默认 24°） */
  readonly alphaAttachZeroRad?: number;
}

export interface GroundEffectResult {
  deltaCd: number;
  deltaCm: number;
  kIge: number;
  attachWeight: number;
}

export function createGroundEffectResult(): GroundEffectResult {
  return { deltaCd: 0, deltaCm: 0, kIge: 1, attachWeight: 0 };
}

/**
 * 原地计算 McCormick 地面效应增量（零堆分配）。
 */
export function evaluateGroundEffect(
  altitudeAglM: number,
  wingSpanM: number,
  alphaRad: number,
  clLift: number,
  cfg: GroundEffectConfig | undefined,
  out: GroundEffectResult
): GroundEffectResult {
  if (!cfg || !cfg.enabled || wingSpanM <= 0) {
    out.deltaCd = 0;
    out.deltaCm = 0;
    out.kIge = 1;
    out.attachWeight = 0;
    return out;
  }

  const rawEta = altitudeAglM / wingSpanM;
  if (rawEta >= 1.0) {
    out.deltaCd = 0;
    out.deltaCm = 0;
    out.kIge = 1;
    out.attachWeight = 0;
    return out;
  }

  const eta = Math.max(rawEta, cfg.etaMin);
  const s = 16 * eta;
  const s2 = s * s;
  const kIge = s2 / (1 + s2);

  const aFull = cfg.alphaAttachFullRad ?? (14 * Math.PI) / 180;
  const aZero = cfg.alphaAttachZeroRad ?? (24 * Math.PI) / 180;
  const absAlpha = Math.abs(alphaRad);
  let wAttach: number;
  if (absAlpha <= aFull) {
    wAttach = 1;
  } else if (absAlpha >= aZero) {
    wAttach = 0;
  } else {
    wAttach = 1 - smoothstep01((absAlpha - aFull) / (aZero - aFull));
  }

  const factor = wAttach * (1 - kIge);
  out.kIge = kIge;
  out.attachWeight = wAttach;
  if (factor === 0) {
    out.deltaCd = 0;
    out.deltaCm = 0;
    return out;
  }
  const invPiEAR = 1 / (Math.PI * cfg.oswaldE * cfg.aspectRatio);
  out.deltaCd = -factor * clLift * clLift * invPiEAR;
  out.deltaCm = -factor * cfg.kDownwash * clLift;
  return out;
}
