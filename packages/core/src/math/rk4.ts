/**
 * 固定步长经典四阶 Runge-Kutta (RK4) 积分器。
 *
 * 设计红线：
 * 1. 初始化时一次性预分配 k1, k2, k3, k4 与 yTmp（Float64Array），步进热路径零堆分配。
 * 2. 严格分离连续状态与离散状态：单步 4 个 stage 共享同一个只读离散输入上下文（ZOH），
 *    绝不在 stage 内部更新飞控或采样随机数。
 * 3. 每完整步结束后调用可选 postStep 回调（例如四元数归一化、连续作动器位置限幅投影）。
 */

export type DerivativeFn<TContext> = (
  t: number,
  state: Float64Array,
  outDeriv: Float64Array,
  ctx: TContext
) => void;

export type PostStepFn<TContext> = (
  tNext: number,
  state: Float64Array,
  dt: number,
  ctx: TContext
) => void;

export class FixedStepRK4<TContext> {
  public readonly dim: number;
  private readonly k1: Float64Array;
  private readonly k2: Float64Array;
  private readonly k3: Float64Array;
  private readonly k4: Float64Array;
  private readonly yTmp: Float64Array;

  constructor(dim: number) {
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new Error(`Invalid RK4 state dimension: ${dim}`);
    }
    this.dim = dim;
    this.k1 = new Float64Array(dim);
    this.k2 = new Float64Array(dim);
    this.k3 = new Float64Array(dim);
    this.k4 = new Float64Array(dim);
    this.yTmp = new Float64Array(dim);
  }

  /**
   * 推进一个固定步长 dt，原地更新 state 并返回 t + dt。
   */
  public step(
    t: number,
    dt: number,
    state: Float64Array,
    deriv: DerivativeFn<TContext>,
    ctx: TContext,
    postStep?: PostStepFn<TContext>
  ): number {
    const n = this.dim;
    const k1 = this.k1;
    const k2 = this.k2;
    const k3 = this.k3;
    const k4 = this.k4;
    const yTmp = this.yTmp;
    const halfDt = 0.5 * dt;

    // Stage 1
    deriv(t, state, k1, ctx);

    // Stage 2
    for (let i = 0; i < n; i++) {
      yTmp[i] = state[i]! + halfDt * k1[i]!;
    }
    deriv(t + halfDt, yTmp, k2, ctx);

    // Stage 3
    for (let i = 0; i < n; i++) {
      yTmp[i] = state[i]! + halfDt * k2[i]!;
    }
    deriv(t + halfDt, yTmp, k3, ctx);

    // Stage 4
    for (let i = 0; i < n; i++) {
      yTmp[i] = state[i]! + dt * k3[i]!;
    }
    deriv(t + dt, yTmp, k4, ctx);

    // Combine
    const dtOver6 = dt / 6;
    for (let i = 0; i < n; i++) {
      state[i] = state[i]! + dtOver6 * (k1[i]! + 2 * k2[i]! + 2 * k3[i]! + k4[i]!);
    }

    const tNext = t + dt;
    if (postStep) {
      postStep(tNext, state, dt, ctx);
    }
    return tNext;
  }
}
