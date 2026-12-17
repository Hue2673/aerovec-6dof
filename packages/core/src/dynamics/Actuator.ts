/**
 * 一阶限速限位作动器动力学模块（严格遵循连续/离散刚性门禁）。
 *
 * 规范要点：
 * - 当 tau >= 4 * dt 时：作为连续状态进入 RK4，
 *   导数 delta_dot = clamp((delta_cmd - delta) / tau, -maxRate, +maxRate)，
 *   并在每完整步末对 delta 做位置限幅投影 [minPos, maxPos]。
 * - 当 tau < 4 * dt（含 tau == 0）时：避免显式 RK4 刚性失稳，自动改用解析指数离散更新。
 */

export interface ActuatorSpec {
  readonly minPos: number;
  readonly maxPos: number;
  readonly maxRate: number;
  readonly tauSec: number;
}

export function clampValue(x: number, min: number, max: number): number {
  return x < min ? min : x > max ? max : x;
}

/**
 * 校验作动器是否满足进入显式 RK4 的非刚性门禁（tau >= 4 * dt）。
 */
export function isActuatorContinuousSafe(tauSec: number, dtSec: number): boolean {
  return tauSec >= 4 * dtSec;
}

/**
 * 连续一阶作动器导数：delta_dot = clamp((clamp(cmd) - pos) / tau, -maxRate, +maxRate)。
 */
export function evaluateContinuousActuatorDerivative(
  currentPos: number,
  commandPos: number,
  spec: ActuatorSpec
): number {
  const clampedCmd = clampValue(commandPos, spec.minPos, spec.maxPos);
  if (spec.tauSec <= 0) {
    return 0;
  }
  const rawRate = (clampedCmd - currentPos) / spec.tauSec;
  return clampValue(rawRate, -spec.maxRate, spec.maxRate);
}

/**
 * 连续作动器完整步末位置限幅投影。
 */
export function projectActuatorPosition(pos: number, spec: ActuatorSpec): number {
  return clampValue(pos, spec.minPos, spec.maxPos);
}

/**
 * 解析指数离散更新（用于 tau < 4 * dt 的快作动器，步边界调用，无条件稳定）。
 */
export function stepExactDiscreteActuator(
  currentPos: number,
  commandPos: number,
  dtSec: number,
  spec: ActuatorSpec
): number {
  const clampedCmd = clampValue(commandPos, spec.minPos, spec.maxPos);
  let targetNext: number;
  if (spec.tauSec <= 1e-12) {
    targetNext = clampedCmd;
  } else {
    const decay = Math.exp(-dtSec / spec.tauSec);
    targetNext = clampedCmd + (currentPos - clampedCmd) * decay;
  }
  const maxStep = spec.maxRate * dtSec;
  const delta = clampValue(targetNext - currentPos, -maxStep, maxStep);
  return clampValue(currentPos + delta, spec.minPos, spec.maxPos);
}
