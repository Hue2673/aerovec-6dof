/**
 * 有限差分线性化器（Linearizer）。
 *
 * 在任意配平点 (x*, u*) 使用中心有限差分计算连续状态空间矩阵：
 *   x_dot ≈ A (x - x*) + B (u - u*)
 * 支持子系统切片提取（如纵向 4 态、横航向 4 态）、全模态特征值求解（不预设实根形态）
 * 以及控制效能矩阵 B 的奇异值与数值秩分析。
 */

import {
  computeRealEigenvalues,
  computeSingularValuesAndRank,
  type ComplexNumber
} from './DenseLinAlg.js';

export type DynamicsVectorFn = (x: Float64Array, u: Float64Array, outXDot: Float64Array) => void;

export interface LinearizedSystem {
  readonly stateDim: number;
  readonly inputDim: number;
  readonly stateNames: readonly string[];
  readonly inputNames: readonly string[];
  /** 状态矩阵 A (stateDim × stateDim，行主序) */
  readonly A: Float64Array;
  /** 控制效能矩阵 B (stateDim × inputDim，行主序) */
  readonly B: Float64Array;
  /** A 矩阵全部特征值（实特征值或共轭复对，按实部升序排列） */
  readonly eigenvalues: readonly ComplexNumber[];
}

export interface LinearizeOptions {
  readonly xTrim: Float64Array;
  readonly uTrim: Float64Array;
  readonly stateNames?: readonly string[];
  readonly inputNames?: readonly string[];
  /** 可选自定义扰动步长 */
  readonly stateSteps?: readonly number[];
  readonly inputSteps?: readonly number[];
}

export function sortEigenvalues(eigs: readonly ComplexNumber[]): ComplexNumber[] {
  return [...eigs].sort((a, b) => {
    if (Math.abs(a.re - b.re) > 1e-9) return a.re - b.re;
    return b.im - a.im;
  });
}

/**
 * 中心有限差分计算线性化状态空间矩阵 (A, B) 及全部特征值。
 */
export function linearizeSystem(
  dynamicsFn: DynamicsVectorFn,
  options: LinearizeOptions
): LinearizedSystem {
  const n = options.xTrim.length;
  const m = options.inputNames ? options.inputNames.length : options.uTrim.length;
  const x = new Float64Array(options.xTrim);
  const u = new Float64Array(options.uTrim);

  const fPlus = new Float64Array(n);
  const fMinus = new Float64Array(n);
  const A = new Float64Array(n * n);
  const B = new Float64Array(n * m);

  for (let j = 0; j < n; j++) {
    const xj = x[j]!;
    const h = options.stateSteps?.[j] ?? Math.max(1e-5, Math.abs(xj) * 1e-5);
    x[j] = xj + h;
    dynamicsFn(x, u, fPlus);
    x[j] = xj - h;
    dynamicsFn(x, u, fMinus);
    x[j] = xj;
    const inv2h = 0.5 / h;
    for (let i = 0; i < n; i++) {
      A[i * n + j] = (fPlus[i]! - fMinus[i]!) * inv2h;
    }
  }

  for (let j = 0; j < m; j++) {
    const uj = u[j]!;
    const h = options.inputSteps?.[j] ?? Math.max(1e-5, Math.abs(uj) * 1e-5);
    u[j] = uj + h;
    dynamicsFn(x, u, fPlus);
    u[j] = uj - h;
    dynamicsFn(x, u, fMinus);
    u[j] = uj;
    const inv2h = 0.5 / h;
    for (let i = 0; i < n; i++) {
      B[i * m + j] = (fPlus[i]! - fMinus[i]!) * inv2h;
    }
  }

  const eigenvalues = sortEigenvalues(computeRealEigenvalues(A, n));
  return {
    stateDim: n,
    inputDim: m,
    stateNames: options.stateNames ?? Array.from({ length: n }, (_, i) => `x${i}`),
    inputNames: options.inputNames ?? Array.from({ length: m }, (_, i) => `u${i}`),
    A,
    B,
    eigenvalues
  };
}

/**
 * 从完整线性化系统中按状态与输入名称（或索引）提取解耦子系统（例如纵向/横航向子系统）并计算其特征值。
 */
export function extractSubsystem(
  sys: LinearizedSystem,
  selectedStates: readonly (number | string)[],
  selectedInputs: readonly (number | string)[]
): LinearizedSystem {
  const sIdx = selectedStates.map((s) =>
    typeof s === 'number' ? s : sys.stateNames.indexOf(s)
  );
  const uIdx = selectedInputs.map((u) =>
    typeof u === 'number' ? u : sys.inputNames.indexOf(u)
  );

  for (const idx of sIdx) {
    if (idx < 0 || idx >= sys.stateDim) {
      throw new Error(`Invalid state selection in extractSubsystem: ${selectedStates.join(', ')}`);
    }
  }
  for (const idx of uIdx) {
    if (idx < 0 || idx >= sys.inputDim) {
      throw new Error(`Invalid input selection in extractSubsystem: ${selectedInputs.join(', ')}`);
    }
  }

  const nSub = sIdx.length;
  const mSub = uIdx.length;
  const Asub = new Float64Array(nSub * nSub);
  const Bsub = new Float64Array(nSub * mSub);

  for (let i = 0; i < nSub; i++) {
    const r = sIdx[i]!;
    for (let j = 0; j < nSub; j++) {
      Asub[i * nSub + j] = sys.A[r * sys.stateDim + sIdx[j]!]!;
    }
    for (let j = 0; j < mSub; j++) {
      Bsub[i * mSub + j] = sys.B[r * sys.inputDim + uIdx[j]!]!;
    }
  }

  return {
    stateDim: nSub,
    inputDim: mSub,
    stateNames: sIdx.map((i) => sys.stateNames[i]!),
    inputNames: uIdx.map((i) => sys.inputNames[i]!),
    A: Asub,
    B: Bsub,
    eigenvalues: sortEigenvalues(computeRealEigenvalues(Asub, nSub))
  };
}

/**
 * 评估控制效能矩阵 B 的奇异值与数值秩。
 */
export function analyzeControlEffectiveness(
  B: Float64Array,
  rows: number,
  cols: number,
  relTol = 1e-9
): { singularValues: Float64Array; rank: number } {
  return computeSingularValuesAndRank(B, rows, cols, relTol);
}
