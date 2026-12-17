/**
 * 松弛长度 + 低速刷毛（Bristle）静摩擦轮胎动力学模型（热路径零堆分配）。
 *
 * 物理组成：
 * 1. 纵向/侧向松弛长度连续状态 (sigmaX, sigmaY) 进入 RK4：
 *      sigmaX_dot = (brakeCmd * v_x - |v_x| * sigmaX) / L_x
 *      sigmaY_dot = (v_y - max(|v_x|, |v_y| / SIGMA_Y_SAT) * sigmaY) / L_y
 *    显式积分时间常数 tau = L / |v_x|，严格对齐 Schema 刚性门禁 V_max * dt_sub / L < 2。
 * 2. 低速刷毛静摩擦连续状态 (bristleX, bristleY) 进入 RK4：
 *    在低速粘滞带 |v| <= v_engage 内以弹性刷毛刚度 k_b 与阻尼 c_b 抵消静止外力、彻底消除驻车蠕动；
 *    高速滑跑期间随速度平滑卸载归零；减速制动期间纯耗散制动与低速粘滞阻尼主导，
 *    并对刷毛施加被动耗散约束（绝不向速度方向做正功弹回），防止低速刹车至静止时出现反号振荡。
 * 3. 摩阻椭圆耦合限幅：sqrt((F_x / F_xmax)^2 + (F_y / F_ymax)^2) <= 1。
 */

import { clampValue } from '../dynamics/Actuator.js';
import { cleanZero } from '../propulsion/types.js';
import type { TireConfig } from '../schema/stiffnessGates.js';

const SIGMA_Y_SAT_MAX = 4.0;
const EPS = 1e-12;

export interface TireEvalResult {
  longForceN: number;
  latForceN: number;
}

export function createTireEvalResult(): TireEvalResult {
  return {
    longForceN: 0,
    latForceN: 0
  };
}

/**
 * 评估单个轮胎的纵向/侧向地面反力，并原地写入 4 维连续轮胎状态导数。
 *
 * @param normalForceN 地面法向力 F_N >= 0 (N)
 * @param vxMs 接地点沿轮系前向速度 v_x (m/s)
 * @param vyMs 接地点沿轮系右向速度 v_y (m/s)
 * @param brakeCmd 刹车指令 [0, 1]
 * @param cfg 轮胎参数配置
 * @param state 完整连续状态向量
 * @param stateOffset 当前轮胎 4 维状态起始下标
 * @param outDeriv 完整连续状态导数向量（可为 null，例如仅查询静力）
 * @param derivOffset 当前轮胎导数起始下标
 * @param outForce 原地输出轮胎纵向/侧向力 (N)
 */
export function evaluateRelaxationTire(
  normalForceN: number,
  vxMs: number,
  vyMs: number,
  brakeCmd: number,
  cfg: TireConfig,
  state: Float64Array,
  stateOffset: number,
  outDeriv: Float64Array | null,
  derivOffset: number,
  outForce: TireEvalResult
): void {
  const sigmaX = state[stateOffset]!;
  const sigmaY = state[stateOffset + 1]!;
  const bristleX = state[stateOffset + 2]!;
  const bristleY = state[stateOffset + 3]!;

  // 1. 离地：轮胎无接触力，连续态以非刚性时间常数平滑归零
  if (normalForceN <= 0) {
    outForce.longForceN = 0;
    outForce.latForceN = 0;
    if (outDeriv !== null) {
      const invTauAir = 1 / cfg.airborneDecayTauSec;
      outDeriv[derivOffset] = -sigmaX * invTauAir;
      outDeriv[derivOffset + 1] = -sigmaY * invTauAir;
      outDeriv[derivOffset + 2] = -bristleX * invTauAir;
      outDeriv[derivOffset + 3] = -bristleY * invTauAir;
    }
    return;
  }

  const uBrake = clampValue(brakeCmd, 0, 1);
  const absVx = Math.abs(vxMs);
  const absVy = Math.abs(vyMs);
  const speedMag = Math.hypot(vxMs, vyMs);

  // 2. 松弛长度连续态导数（显式极点 -|v_x| / L）
  const invLx = 1 / cfg.relaxationLengthLongM;
  const invLy = 1 / cfg.relaxationLengthLatM;
  // 松刹车极低速时允许残留 sigmaX 温和衰减，避免零速长期卡在旧刹车记忆值
  const bleedVx = uBrake < 1e-3 ? 0.05 : 0;
  const dSigmaX = (uBrake * vxMs - (absVx + bleedVx) * sigmaX) * invLx;

  const effRelaxSpeedY = Math.max(absVx, absVy / SIGMA_Y_SAT_MAX);
  const dSigmaY = (vyMs - effRelaxSpeedY * sigmaY) * invLy;

  // 3. 摩阻极限与松弛长度动态力
  const muLongEff =
    cfg.rollingFrictionCoeff + uBrake * (cfg.brakeFrictionCoeff - cfg.rollingFrictionCoeff);
  const fxMax = muLongEff * normalForceN;
  const fyMax = cfg.lateralFrictionCoeff * normalForceN;

  // 纵向动态摩擦：滚阻常驻 + 经松弛长度 sigmaX 调制的制动力，纯耗散且在 v_x -> 0 处严格过原点
  const tanhGain = Math.tanh(cfg.longitudinalSlipGain);
  const relaxMod =
    tanhGain > EPS ? Math.min(1, Math.tanh(cfg.longitudinalSlipGain * Math.abs(sigmaX)) / tanhGain) : 0;
  const muLongDyn =
    cfg.rollingFrictionCoeff + (cfg.brakeFrictionCoeff - cfg.rollingFrictionCoeff) * relaxMod;

  const vTrans = cfg.lowSpeedTransitionMs;
  const vxDir = vxMs / Math.hypot(vxMs, vTrans);
  const fxDyn = -muLongDyn * normalForceN * vxDir;

  // 侧向动态摩擦：高速由松弛长度侧偏角 sigmaY 主导，极低速平滑过渡到纯耗散侧向阻尼
  const v2 = vxMs * vxMs;
  const vt2 = vTrans * vTrans;
  const wRoll = v2 / (v2 + vt2);
  const fyRelax = -fyMax * Math.tanh((cfg.corneringStiffnessPerLoad * sigmaY) / Math.max(cfg.lateralFrictionCoeff, EPS));
  const vyDir = vyMs / Math.hypot(vyMs, vTrans);
  const fyLowVisc = -fyMax * vyDir;
  const fyDyn = wRoll * fyRelax + (1 - wRoll) * fyLowVisc;

  // 4. 低速刷毛（Bristle）静摩擦动力学
  // 刷毛纵向等效刚度随当前可用摩擦占比缩放，避免松刹车起步被静摩擦卡死
  const brakeStiffScale = Math.max(
    muLongEff / Math.max(cfg.brakeFrictionCoeff, EPS),
    cfg.rollingFrictionCoeff / Math.max(cfg.brakeFrictionCoeff, EPS)
  );
  const kbX = cfg.bristleStiffnessNPerM * brakeStiffScale;
  const cbX = cfg.bristleDampingNsPerM * brakeStiffScale;
  const kbY = cfg.bristleStiffnessNPerM;
  const cbY = cfg.bristleDampingNsPerM;

  const bxMax = Math.max(fxMax / Math.max(kbX, EPS), 1e-6);
  const byMax = Math.max(fyMax / Math.max(kbY, EPS), 1e-6);

  // 低速刷毛捕捉权重 w_stick = 1 / (1 + (|v| / v_engage)^4)
  const vRatio = speedMag / cfg.bristleEngageSpeedMs;
  const vRatio2 = vRatio * vRatio;
  const wStick = 1 / (1 + vRatio2 * vRatio2);
  const invTauUnload = 1 / Math.max(cfg.airborneDecayTauSec, 0.02);

  // LuGre 形式刷毛演化（高速时平滑卸载回零，低速驻车时积分抗蠕动）
  const dBristleX =
    wStick * (vxMs - (absVx / bxMax) * bristleX) - (1 - wStick) * bristleX * invTauUnload;
  const dBristleY =
    wStick * (vyMs - (absVy / byMax) * bristleY) - (1 - wStick) * bristleY * invTauUnload;

  // 刷毛弹性-阻尼静摩擦力：
  // 阻尼项 -c_b * b_dot 始终完整保留；弹性项 -k_b * b 在抵抗运动或零速静平衡时 100% 生效，
  // 仅当其与瞬时速度同向（企图做正功回弹加速）时平滑耗散卸荷，杜绝刹车停驻后往复弹跳。
  const elFx = -kbX * bristleX;
  const elFy = -kbY * bristleY;
  const reboundScaleX =
    elFx * vxMs > 0 ? 1 / (1 + (vxMs / 1e-4) * (vxMs / 1e-4)) : 1;
  const reboundScaleY =
    elFy * vyMs > 0 ? 1 / (1 + (vyMs / 1e-4) * (vyMs / 1e-4)) : 1;

  let fxBristle = wStick * (reboundScaleX * elFx - cbX * dBristleX);
  let fyBristle = wStick * (reboundScaleY * elFy - cbY * dBristleY);

  // 刷毛力幅值钳位在静摩擦包络内
  fxBristle = clampValue(fxBristle, -fxMax, fxMax);
  fyBristle = clampValue(fyBristle, -fyMax, fyMax);

  // 5. 合成纵向/侧向力并投影到摩擦椭圆
  let fxRaw = fxDyn + fxBristle;
  let fyRaw = fyDyn + fyBristle;

  // 制动或低速驻车下再次保证总摩擦力不超过椭圆包络
  const nx = fxMax > EPS ? fxRaw / fxMax : 0;
  const ny = fyMax > EPS ? fyRaw / fyMax : 0;
  const ellNorm = Math.hypot(nx, ny);
  if (ellNorm > 1) {
    const invEll = 1 / ellNorm;
    fxRaw *= invEll;
    fyRaw *= invEll;
  }

  outForce.longForceN = cleanZero(fxRaw);
  outForce.latForceN = cleanZero(fyRaw);

  if (outDeriv !== null) {
    outDeriv[derivOffset] = dSigmaX;
    outDeriv[derivOffset + 1] = dSigmaY;
    outDeriv[derivOffset + 2] = dBristleX;
    outDeriv[derivOffset + 3] = dBristleY;
  }
}

/**
 * 步末轮胎状态保护性投影（防止异常大步长扰动导致连续态越界）。
 */
export function projectTireContinuousState(
  cfg: TireConfig,
  state: Float64Array,
  stateOffset: number
): void {
  state[stateOffset] = clampValue(state[stateOffset]!, -1.2, 1.2);
  state[stateOffset + 1] = clampValue(state[stateOffset + 1]!, -SIGMA_Y_SAT_MAX, SIGMA_Y_SAT_MAX);
  // 刷毛微变形物理上限（绝不超过半个松弛长度）
  const maxBristleX = Math.max(0.5 * cfg.relaxationLengthLongM, 0.05);
  const maxBristleY = Math.max(0.5 * cfg.relaxationLengthLatM, 0.05);
  state[stateOffset + 2] = clampValue(state[stateOffset + 2]!, -maxBristleX, maxBristleX);
  state[stateOffset + 3] = clampValue(state[stateOffset + 3]!, -maxBristleY, maxBristleY);
}
