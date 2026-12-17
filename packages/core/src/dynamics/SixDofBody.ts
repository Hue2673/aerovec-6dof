/**
 * 6-DOF 刚体与 Thomson 变质量动力学内核。
 *
 * 状态向量固定头部布局（前 13 维，全链路 SI + FRD + NED）：
 *   [0..2]   p_e   = [N, E, D]              NED 世界位置 (m)，海拔 h = -D
 *   [3..6]   q_att = [q0, q1, q2, q3]       姿态四元数（标量在前）
 *   [7..9]   v_b   = [u, v, w]              FRD 机体系速度 (m/s)
 *   [10..12] w_b   = [p, q, r]              FRD 机体系角速度 (rad/s)
 *   [13 .. 13 + nVarMass - 1]               可变质量块 m_i (kg)
 *
 * 动力学方程（严格对齐实施计划 4.1 节）：
 *   v_b_dot = F_total / m + g_b - w_b × v_b
 *   w_b_dot = I^{-1} ( M_cg - w_b × (I w_b) - w_b × H_rotor - I_rotor * Omega_dot + M_jet_damp )
 *   q_dot   = 0.5 * q_att ⊗ [0, p, q, r]^T
 *   p_e_dot = R_{b->e}(q_att) * v_b
 * 其中火箭射流阻尼力矩：
 *   M_jet_damp = -mdot_p * (r_e - r_cg) × (w_b × (r_e - r_cg))
 *
 * 注：在燃油/装药缓变下忽略 r_cg_dot 的二阶科氏交叉项（误差量级 O(mdot * |r_cg_dot| / F)）。
 * 每个 RK4 子阶段均重算瞬时质心 r_cg、完整 3x3 惯性张量 I 及 I^{-1}；步末归一化四元数。
 */

import { evaluateGravity, type GravityMode } from '../atmosphere/ISA1976.js';
import {
  createMassSnapshot,
  smoothMassFlowCutoff,
  type MassPropertiesModel,
  type MassSnapshot
} from '../mass/MassProperties.js';
import { mat3MulVec } from '../math/mat3.js';
import {
  quatDerivative,
  quatNormalize,
  quatRotateBodyToNed,
  quatRotateNedToBody
} from '../math/quat.js';
import { FixedStepRK4 } from '../math/rk4.js';
import { createVec3, vec3Cross, vec3Set, vec3Sub, vec3Zero } from '../math/vec3.js';

export const STATE_IDX_POS = 0;
export const STATE_IDX_QUAT = 3;
export const STATE_IDX_VEL = 7;
export const STATE_IDX_OMEGA = 10;
export const STATE_IDX_VAR_MASS = 13;

/**
 * 单个 RK4 子阶段的外力/外力矩/推进变质量输出工作区（预分配，零堆分配）。
 */
export interface SixDofLoads {
  /** 机体系合力 F_total = F_aero + F_prop + F_ram + F_gear (N) */
  readonly forceBodyN: Float64Array;
  /** 绕瞬时质心的机体系合力矩 M_cg (N*m) */
  readonly momentCgNm: Float64Array;
  /** 旋转转子总角动量 H_rotor (N*m*s)，FRD 机体系 */
  readonly rotorAngularMomentumNms: Float64Array;
  /** 转子加速反扭矩源项 I_rotor * Omega_dot (N*m)，方程中按减号进入 */
  readonly rotorAccelTorqueNm: Float64Array;
  /** 火箭喷口排气面参考点 r_e（结构基准 FRD，m） */
  readonly jetExitPointM: Float64Array;
  /** 火箭推进剂总质量流出率 mdot_p >= 0 (kg/s)，用于 Thomson 射流阻尼力矩 */
  jetMassFlowRateKgS: number;
  /** 各可变质量块的指令质量消耗率 >= 0 (kg/s)（长度 >= nVarMass） */
  readonly commandedBurnRatesKgS: Float64Array;
}

export function createSixDofLoads(variableMassCount: number): SixDofLoads {
  return {
    forceBodyN: createVec3(),
    momentCgNm: createVec3(),
    rotorAngularMomentumNms: createVec3(),
    rotorAccelTorqueNm: createVec3(),
    jetExitPointM: createVec3(),
    jetMassFlowRateKgS: 0,
    commandedBurnRatesKgS: new Float64Array(variableMassCount)
  };
}

export function clearSixDofLoads(loads: SixDofLoads): void {
  vec3Zero(loads.forceBodyN);
  vec3Zero(loads.momentCgNm);
  vec3Zero(loads.rotorAngularMomentumNms);
  vec3Zero(loads.rotorAccelTorqueNm);
  vec3Zero(loads.jetExitPointM);
  loads.jetMassFlowRateKgS = 0;
  loads.commandedBurnRatesKgS.fill(0);
}

/**
 * 外部物理载荷回调：在每个 RK4 子阶段调用，将所有力/力矩原地写入 outLoads。
 */
export type ForceMomentEvaluator<TDiscreteCtx> = (
  t: number,
  state: Float64Array,
  mass: MassSnapshot,
  discreteCtx: TDiscreteCtx,
  outLoads: SixDofLoads
) => void;

export interface SixDofStepOptions<TDiscreteCtx> {
  readonly gravityMode?: GravityMode;
  readonly evaluator: ForceMomentEvaluator<TDiscreteCtx>;
  readonly discreteCtx: TDiscreteCtx;
  /** 外部耦合 RK4 直接调用 computeDerivative 时透传的当前子步长 (s)，用于启用 1.5*mdot*dt 自适应空箱截止 */
  readonly stepDtSec?: number;
}

/**
 * 预分配的 6-DOF 刚体/变质量动力学求解器（零堆分配热路径）。
 */
export class SixDofBody<TDiscreteCtx = undefined> {
  public readonly massModel: MassPropertiesModel;
  public readonly stateDim: number;
  private readonly rk4: FixedStepRK4<SixDofStepOptions<TDiscreteCtx>>;
  private activeStepDt = 0;

  // 全部热路径临时缓冲区在构造时一次性预分配
  private readonly massSnap: MassSnapshot;
  private readonly loads: SixDofLoads;
  private readonly qNormTmp = new Float64Array(4);
  private readonly gNedTmp = createVec3();
  private readonly gBodyTmp = createVec3();
  private readonly omegaCrossVTmp = createVec3();
  private readonly iOmegaTmp = createVec3();
  private readonly omegaCrossIOmegaTmp = createVec3();
  private readonly omegaCrossHRotorTmp = createVec3();
  private readonly dExitTmp = createVec3();
  private readonly omegaCrossDExitTmp = createVec3();
  private readonly jetDampTmp = createVec3();
  private readonly netMomentTmp = createVec3();

  constructor(massModel: MassPropertiesModel) {
    this.massModel = massModel;
    this.stateDim = STATE_IDX_VAR_MASS + massModel.variableMassCount;
    this.rk4 = new FixedStepRK4<SixDofStepOptions<TDiscreteCtx>>(this.stateDim);
    this.massSnap = createMassSnapshot();
    this.loads = createSixDofLoads(massModel.variableMassCount);
  }

  public createState(): Float64Array {
    const s = new Float64Array(this.stateDim);
    s[STATE_IDX_QUAT] = 1; // 单位四元数
    this.massModel.writeInitialVariableMasses(s, STATE_IDX_VAR_MASS);
    return s;
  }

  /** 读取当前状态下的质量/质心/惯量快照（写入调用方预分配缓冲或内部快照） */
  public evaluateMass(state: Float64Array, out: MassSnapshot = this.massSnap): MassSnapshot {
    return this.massModel.evaluateInPlace(state, STATE_IDX_VAR_MASS, out);
  }

  /**
   * 计算给定状态与离散上下文下的完整连续状态导数（零堆分配，也可直接供配平器/线性化器复用）。
   */
  public computeDerivative(
    t: number,
    state: Float64Array,
    outDeriv: Float64Array,
    options: SixDofStepOptions<TDiscreteCtx>
  ): void {
    // 1. 每个 RK4 子阶段均重算瞬时质心、完整 3x3 惯性张量与逆矩阵
    const mass = this.massModel.evaluateInPlace(state, STATE_IDX_VAR_MASS, this.massSnap);

    // 2. 子阶段内使用归一化临时四元数以保持旋转矩阵正交
    quatNormalize(this.qNormTmp, state, 0, STATE_IDX_QUAT);

    // 3. 评估外力、外力矩、转子项与变质量流率
    clearSixDofLoads(this.loads);
    options.evaluator(t, state, mass, options.discreteCtx, this.loads);

    // 4. 运动学位置导数：p_e_dot = R_{b->e}(q_att) * v_b
    quatRotateBodyToNed(outDeriv, this.qNormTmp, state, STATE_IDX_POS, 0, STATE_IDX_VEL);

    // 5. 四元数运动学导数：直接使用子阶段原始状态以严格保持 RK4 四阶精度（完整步末再归一化）
    quatDerivative(outDeriv, state, state, STATE_IDX_QUAT, STATE_IDX_QUAT, STATE_IDX_OMEGA);

    // 6. 重力加速度转至 FRD 机体系（NED 下海拔 h = -D，重力沿 +D）
    const altitudeM = -state[STATE_IDX_POS + 2]!;
    const g = evaluateGravity(altitudeM, options.gravityMode ?? 'inverse_square');
    vec3Set(this.gNedTmp, 0, 0, g);
    quatRotateNedToBody(this.gBodyTmp, this.qNormTmp, this.gNedTmp);

    // 7. 平动动力学：v_b_dot = F_total / m + g_b - w_b × v_b
    vec3Cross(this.omegaCrossVTmp, state, state, 0, STATE_IDX_OMEGA, STATE_IDX_VEL);
    const invM = 1 / mass.totalMassKg;
    outDeriv[STATE_IDX_VEL] =
      this.loads.forceBodyN[0]! * invM + this.gBodyTmp[0]! - this.omegaCrossVTmp[0]!;
    outDeriv[STATE_IDX_VEL + 1] =
      this.loads.forceBodyN[1]! * invM + this.gBodyTmp[1]! - this.omegaCrossVTmp[1]!;
    outDeriv[STATE_IDX_VEL + 2] =
      this.loads.forceBodyN[2]! * invM + this.gBodyTmp[2]! - this.omegaCrossVTmp[2]!;

    // 8. 转动动力学：w_b_dot = I^{-1}(M_cg - w_b × (I w_b) - w_b × H_rotor - I_rotor*Omega_dot + M_jet_damp)
    mat3MulVec(this.iOmegaTmp, mass.inertia, state, 0, 0, STATE_IDX_OMEGA);
    vec3Cross(this.omegaCrossIOmegaTmp, state, this.iOmegaTmp, 0, STATE_IDX_OMEGA, 0);
    vec3Cross(
      this.omegaCrossHRotorTmp,
      state,
      this.loads.rotorAngularMomentumNms,
      0,
      STATE_IDX_OMEGA,
      0
    );

    // 火箭射流阻尼力矩：M_jet_damp = -mdot_p * (r_e - r_cg) × (w_b × (r_e - r_cg))
    const mdotJet = this.loads.jetMassFlowRateKgS;
    if (mdotJet > 0) {
      vec3Sub(this.dExitTmp, this.loads.jetExitPointM, mass.cgM);
      vec3Cross(this.omegaCrossDExitTmp, state, this.dExitTmp, 0, STATE_IDX_OMEGA, 0);
      vec3Cross(this.jetDampTmp, this.dExitTmp, this.omegaCrossDExitTmp);
      this.jetDampTmp[0] = -mdotJet * this.jetDampTmp[0]!;
      this.jetDampTmp[1] = -mdotJet * this.jetDampTmp[1]!;
      this.jetDampTmp[2] = -mdotJet * this.jetDampTmp[2]!;
    } else {
      vec3Zero(this.jetDampTmp);
    }

    this.netMomentTmp[0] =
      this.loads.momentCgNm[0]! -
      this.omegaCrossIOmegaTmp[0]! -
      this.omegaCrossHRotorTmp[0]! -
      this.loads.rotorAccelTorqueNm[0]! +
      this.jetDampTmp[0]!;
    this.netMomentTmp[1] =
      this.loads.momentCgNm[1]! -
      this.omegaCrossIOmegaTmp[1]! -
      this.omegaCrossHRotorTmp[1]! -
      this.loads.rotorAccelTorqueNm[1]! +
      this.jetDampTmp[1]!;
    this.netMomentTmp[2] =
      this.loads.momentCgNm[2]! -
      this.omegaCrossIOmegaTmp[2]! -
      this.omegaCrossHRotorTmp[2]! -
      this.loads.rotorAccelTorqueNm[2]! +
      this.jetDampTmp[2]!;

    mat3MulVec(outDeriv, mass.inertiaInv, this.netMomentTmp, STATE_IDX_OMEGA, 0, 0);

    // 9. 可变质量导数（带步长自适应空箱 C^1 平滑截止，数学保证 RK4 任意子阶段内 m_i >= 0）
    const dtEff = options.stepDtSec ?? this.activeStepDt;
    const nVar = this.massModel.variableMassCount;
    for (let i = 0; i < nVar; i++) {
      const vm = this.massModel.variableMasses[i]!;
      const curM = state[STATE_IDX_VAR_MASS + i]!;
      const cmdRate = this.loads.commandedBurnRatesKgS[i]!;
      const cfgCutoff = vm.emptyCutoffKg ?? 1e-3;
      const adaptiveCutoff =
        dtEff > 0 ? Math.max(cfgCutoff, 1.5 * cmdRate * dtEff) : cfgCutoff;
      const effRate = smoothMassFlowCutoff(curM, cmdRate, adaptiveCutoff);
      outDeriv[STATE_IDX_VAR_MASS + i] = -effRate;
    }
  }

  private readonly boundDeriv = (
    t: number,
    state: Float64Array,
    outDeriv: Float64Array,
    options: SixDofStepOptions<TDiscreteCtx>
  ): void => {
    this.computeDerivative(t, state, outDeriv, options);
  };

  private readonly boundPostStep = (_tNext: number, state: Float64Array): void => {
    // 步末四元数严格归一化
    quatNormalize(state, state, STATE_IDX_QUAT, STATE_IDX_QUAT);
    // 保护性钳位极小浮点下溢
    const nVar = this.massModel.variableMassCount;
    for (let i = 0; i < nVar; i++) {
      const idx = STATE_IDX_VAR_MASS + i;
      if (state[idx]! < 0) {
        state[idx] = 0;
      }
    }
  };

  /**
   * 使用 RK4 推进一个固定步长 dt，原地更新 state 并返回 t + dt。
   */
  public step(
    t: number,
    dt: number,
    state: Float64Array,
    options: SixDofStepOptions<TDiscreteCtx>
  ): number {
    this.activeStepDt = dt;
    try {
      return this.rk4.step(t, dt, state, this.boundDeriv, options, this.boundPostStep);
    } finally {
      this.activeStepDt = 0;
    }
  }
}
