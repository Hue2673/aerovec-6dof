/**
 * 外挂附加阻力模型（StoreDrag）。
 * 仅对处于挂载状态（attached === true）的外挂叠加亚/跨/超声速阻力增量，分离后立即清零。
 */

import { smoothstep01 } from '../math/interp.js';

export interface StoreDragSpec {
  readonly id: string;
  /** 亚声速附加阻力系数 ΔCD_sub（已按载机参考翼面积 S 无量纲化） */
  readonly cdSubsonic: number;
  /** 跨声速波阻峰附加增量 ΔCD_transonic_peak */
  readonly cdTransonicPeak: number;
  /** 超声速附加阻力系数 ΔCD_supersonic */
  readonly cdSupersonic: number;
  /** 当前是否处于挂载状态（分离后设为 false 立即清零） */
  attached: boolean;
}

export function evaluateSingleStoreDragCd(mach: number, store: StoreDragSpec): number {
  if (!store.attached) return 0;
  if (mach <= 0.8) return store.cdSubsonic;
  if (mach <= 1.05) {
    const u = smoothstep01((mach - 0.8) / 0.25);
    return store.cdSubsonic + store.cdTransonicPeak * u;
  }
  if (mach <= 1.4) {
    const u = smoothstep01((mach - 1.05) / 0.35);
    const peak = store.cdSubsonic + store.cdTransonicPeak;
    return peak * (1 - u) + store.cdSupersonic * u;
  }
  return store.cdSupersonic;
}

export function evaluateTotalStoreDragCd(
  mach: number,
  stores: readonly StoreDragSpec[] | undefined
): number {
  if (!stores || stores.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < stores.length; i++) {
    total += evaluateSingleStoreDragCd(mach, stores[i]!);
  }
  return total;
}
