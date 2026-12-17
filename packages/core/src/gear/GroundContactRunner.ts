/**
 * 接地期间整机 N * 200Hz 固定子步长耦合推进器（热路径零堆分配）。
 *
 * 严格遵循实施计划 4.4.4 节架构契约：
 * 1. 在基础步长（默认 200Hz，dt_base = 0.005s）步边界判定是否接地或即将触地；
 * 2. 若未接地，以单个基础步长 dt_base 推进联合 RK4（6-DOF + 轮胎衰减态）；
 * 3. 若接地，保持全部离散上下文与起落架控制指令严格零阶保持（ZOH），
 *    将整机 6-DOF 刚体、可变质量、外部气动/推进载荷与全部起落架/轮胎连续状态
 *    以固定 N 个子步长 dt_sub = dt_base / N（如 N=4 => 800Hz, 1.25ms）同步 RK4 积分。
 */

import type { GravityMode } from '../atmosphere/ISA1976.js';
import {
  SixDofBody,
  STATE_IDX_QUAT,
  STATE_IDX_VAR_MASS,
  type ForceMomentEvaluator,
  type SixDofLoads,
  type SixDofStepOptions
} from '../dynamics/SixDofBody.js';
import { createMassSnapshot, type MassSnapshot } from '../mass/MassProperties.js';
import { quatNormalize } from '../math/quat.js';
import { FixedStepRK4 } from '../math/rk4.js';
import { LandingGearSystem } from './LandingGear.js';
import {
  accumulateGearToSixDofLoads,
  createDefaultGearControl,
  type GearControlInput,
  type LandingGearOutput
} from './types.js';

export interface GroundStepSummary {
  /** 本基础步实际执行的 RK4 子步数（1 或 N） */
  substepsExecuted: number;
  /** 本基础步是否启用了接地固定子步长 */
  usedContactSubsteps: boolean;
  /** 本基础步内观测到的最大起落架行程比 max(s / s_max) */
  peakStrokeRatio: number;
  /** 本基础步内观测到的最大穿地深度 (m) */
  peakPenetrationM: number;
  /** 本基础步内观测到的最大总法向载荷 (N) */
  peakTotalNormalForceN: number;
  /** 本基础步内最大接地支柱数 */
  peakContactCount: number;
}

export function createGroundStepSummary(): GroundStepSummary {
  return {
    substepsExecuted: 0,
    usedContactSubsteps: false,
    peakStrokeRatio: 0,
    peakPenetrationM: 0,
    peakTotalNormalForceN: 0,
    peakContactCount: 0
  };
}

export interface GroundContactStepOptions<TDiscreteCtx> {
  readonly gravityMode?: GravityMode;
  /** 除起落架以外的外部载荷评估器（气动、推进等，可选） */
  readonly externalEvaluator?: ForceMomentEvaluator<TDiscreteCtx>;
  readonly discreteCtx: TDiscreteCtx;
  readonly gearControl?: GearControlInput;
}

interface InternalCoupledCtx<TDiscreteCtx> {
  stepOptions: GroundContactStepOptions<TDiscreteCtx>;
  activeControl: GearControlInput;
  outDerivRef: Float64Array | null;
  summary: GroundStepSummary;
}

/**
 * 耦合 6-DOF 刚体与多支柱松弛长度起落架的固定子步长求解器。
 */
export class GroundContactRunner<TDiscreteCtx = undefined> {
  public readonly body: SixDofBody<InternalCoupledCtx<TDiscreteCtx>>;
  public readonly gear: LandingGearSystem;
  public readonly tireStateOffset: number;
  public readonly totalStateDim: number;

  private readonly rk4: FixedStepRK4<InternalCoupledCtx<TDiscreteCtx>>;
  private readonly massSnap: MassSnapshot;
  public readonly lastGearOutput: LandingGearOutput;
  private readonly defaultControl: GearControlInput = createDefaultGearControl();
  private readonly internalCtx: InternalCoupledCtx<TDiscreteCtx>;
  private readonly sixDofOpts: {
    gravityMode: GravityMode;
    stepDtSec: number;
    readonly discreteCtx: InternalCoupledCtx<TDiscreteCtx>;
    readonly evaluator: ForceMomentEvaluator<InternalCoupledCtx<TDiscreteCtx>>;
  };

  constructor(body: SixDofBody<unknown>, gear: LandingGearSystem) {
    // 复用 SixDofBody 实例（通过内部上下文转发）
    this.body = body as unknown as SixDofBody<InternalCoupledCtx<TDiscreteCtx>>;
    this.gear = gear;
    this.tireStateOffset = body.stateDim;
    this.totalStateDim = body.stateDim + gear.continuousStateDim;
    this.rk4 = new FixedStepRK4<InternalCoupledCtx<TDiscreteCtx>>(this.totalStateDim);
    this.massSnap = createMassSnapshot();
    this.lastGearOutput = gear.createOutput();

    this.internalCtx = {
      stepOptions: { discreteCtx: undefined as TDiscreteCtx },
      activeControl: this.defaultControl,
      outDerivRef: null,
      summary: createGroundStepSummary()
    };

    this.sixDofOpts = {
      gravityMode: 'inverse_square',
      stepDtSec: gear.baseStepDtSec,
      discreteCtx: this.internalCtx,
      evaluator: this.coupledLoadsEvaluator
    };
  }

  /**
   * 分配完整联合连续状态向量：[SixDofState (13 + nVarMass), TireStates (4 * nGear)]。
   */
  public createState(): Float64Array {
    const s = new Float64Array(this.totalStateDim);
    const bodyInit = this.body.createState();
    s.set(bodyInit, 0);
    return s;
  }

  private readonly coupledLoadsEvaluator: ForceMomentEvaluator<
    InternalCoupledCtx<TDiscreteCtx>
  > = (
    t: number,
    state: Float64Array,
    mass: MassSnapshot,
    ctx: InternalCoupledCtx<TDiscreteCtx>,
    outLoads: SixDofLoads
  ): void => {
    const ext = ctx.stepOptions.externalEvaluator;
    if (ext) {
      ext(t, state, mass, ctx.stepOptions.discreteCtx, outLoads);
    }

    this.gear.evaluateInPlace(
      state,
      mass,
      this.tireStateOffset,
      ctx.activeControl,
      this.lastGearOutput,
      ctx.outDerivRef,
      this.tireStateOffset
    );
    accumulateGearToSixDofLoads(this.lastGearOutput, outLoads);

    // 记录子阶段内观测到的峰值冲击与穿地指标（绝不漏记子步峰值）
    const sum = ctx.summary;
    if (this.lastGearOutput.maxStrokeRatio > sum.peakStrokeRatio) {
      sum.peakStrokeRatio = this.lastGearOutput.maxStrokeRatio;
    }
    if (this.lastGearOutput.maxPenetrationM > sum.peakPenetrationM) {
      sum.peakPenetrationM = this.lastGearOutput.maxPenetrationM;
    }
    if (this.lastGearOutput.totalNormalForceN > sum.peakTotalNormalForceN) {
      sum.peakTotalNormalForceN = this.lastGearOutput.totalNormalForceN;
    }
    if (this.lastGearOutput.contactCount > sum.peakContactCount) {
      sum.peakContactCount = this.lastGearOutput.contactCount;
    }
  };

  private readonly boundCoupledDerivative = (
    t: number,
    state: Float64Array,
    outDeriv: Float64Array,
    ctx: InternalCoupledCtx<TDiscreteCtx>
  ): void => {
    ctx.outDerivRef = outDeriv;
    this.body.computeDerivative(t, state, outDeriv, this.sixDofOpts);
  };

  private readonly boundPostSubstep = (
    _tNext: number,
    state: Float64Array
  ): void => {
    // 每子步末四元数严格归一化
    quatNormalize(state, state, STATE_IDX_QUAT, STATE_IDX_QUAT);
    // 可变质量非负保护
    const nVar = this.body.massModel.variableMassCount;
    for (let i = 0; i < nVar; i++) {
      const idx = STATE_IDX_VAR_MASS + i;
      if (state[idx]! < 0) {
        state[idx] = 0;
      }
    }
    // 轮胎松弛与刷毛状态边界保护投影
    this.gear.postStepProject(state, this.tireStateOffset);
  };

  /**
   * 推进一个基础步长（默认 200Hz = 0.005s）。
   * 步边界判定接地后，整机以固定 N * 200Hz 子步长推进，期间离散控制与上下文严格 ZOH。
   */
  public stepBase(
    t: number,
    state: Float64Array,
    options: GroundContactStepOptions<TDiscreteCtx>,
    outSummary?: GroundStepSummary,
    baseDtSec: number = this.gear.baseStepDtSec
  ): number {
    const activeControl = options.gearControl ?? this.defaultControl;
    const summary = outSummary ?? createGroundStepSummary();
    summary.substepsExecuted = 0;
    summary.usedContactSubsteps = false;
    summary.peakStrokeRatio = 0;
    summary.peakPenetrationM = 0;
    summary.peakTotalNormalForceN = 0;
    summary.peakContactCount = 0;

    // 1. 在基础步边界判定是否处于接地或本步内即将触地
    const mass = this.body.evaluateMass(state, this.massSnap);
    const useSubsteps = this.gear.shouldUseContactSubsteps(
      state,
      mass,
      baseDtSec,
      activeControl.deployed
    );

    const nSub = useSubsteps ? this.gear.substepsOnContact : 1;
    const dtSub = baseDtSec / nSub;

    this.internalCtx.stepOptions = options;
    this.internalCtx.activeControl = activeControl;
    this.internalCtx.summary = summary;
    this.sixDofOpts.gravityMode = options.gravityMode ?? 'inverse_square';
    this.sixDofOpts.stepDtSec = dtSub;

    let tCur = t;
    for (let s = 0; s < nSub; s++) {
      tCur = this.rk4.step(
        tCur,
        dtSub,
        state,
        this.boundCoupledDerivative,
        this.internalCtx,
        this.boundPostSubstep
      );
    }

    summary.substepsExecuted = nSub;
    summary.usedContactSubsteps = useSubsteps;
    return t + baseDtSec;
  }

  /**
   * 在当前状态评估一次起落架瞬时快照（用于遥测读取，不推进状态）。
   */
  public inspectGear(
    state: Float64Array,
    gearControl: GearControlInput = this.defaultControl,
    outGear: LandingGearOutput = this.lastGearOutput
  ): LandingGearOutput {
    const mass = this.body.evaluateMass(state, this.massSnap);
    this.gear.evaluateInPlace(
      state,
      mass,
      this.tireStateOffset,
      gearControl,
      outGear,
      null,
      this.tireStateOffset
    );
    return outGear;
  }
}
