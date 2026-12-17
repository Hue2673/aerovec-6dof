/**
 * 通用 Newton-Raphson / Levenberg-Marquardt (LM) 非线性配平求解器。
 *
 * 目标：在满足变量上下界约束下求解非线性残差方程 r(z) = 0，
 * 使归一化无穷范数残差 ||r||_inf < tol（阶段 2a 门禁 < 1e-6，默认收敛至 < 1e-10）。
 */

import { solveLinearSystem } from './DenseLinAlg.js';

export type TrimResidualFn = (z: Float64Array, outResidual: Float64Array) => void;

export interface TrimSolverOptions {
  /** 初始猜测向量 z0 */
  readonly initialGuess: readonly number[];
  /** 残差维度 m（须满足 m >= z0.length） */
  readonly residualDim: number;
  /** 可选下界与上界 */
  readonly lowerBounds?: readonly number[];
  readonly upperBounds?: readonly number[];
  /** 可选有限差分扰动步长（按每个未知量单独指定） */
  readonly fdSteps?: readonly number[];
  /** 归一化残差无穷范数收敛容差，默认 1e-10 */
  readonly tolerance?: number;
  /** 最大迭代次数，默认 80 */
  readonly maxIterations?: number;
}

export interface TrimSolverResult {
  readonly converged: boolean;
  readonly iterations: number;
  readonly solution: Float64Array;
  readonly residual: Float64Array;
  readonly maxAbsResidual: number;
  readonly residualL2: number;
}

function clampToBounds(
  z: Float64Array,
  lower?: readonly number[],
  upper?: readonly number[]
): void {
  for (let i = 0; i < z.length; i++) {
    let v = z[i]!;
    if (lower && v < lower[i]!) v = lower[i]!;
    if (upper && v > upper[i]!) v = upper[i]!;
    z[i] = v;
  }
}

function residualNorms(r: Float64Array): { inf: number; l2Sq: number } {
  let inf = 0;
  let l2Sq = 0;
  for (let i = 0; i < r.length; i++) {
    const v = r[i]!;
    const a = Math.abs(v);
    if (a > inf) inf = a;
    l2Sq += v * v;
  }
  return { inf, l2Sq };
}

/**
 * 执行 Levenberg-Marquardt / 阻尼牛顿配平求解。
 */
export function solveTrimLM(
  residualFn: TrimResidualFn,
  options: TrimSolverOptions
): TrimSolverResult {
  const n = options.initialGuess.length;
  const m = options.residualDim;
  const tol = options.tolerance ?? 1e-10;
  const maxIter = options.maxIterations ?? 80;

  const z = new Float64Array(options.initialGuess);
  clampToBounds(z, options.lowerBounds, options.upperBounds);

  const r = new Float64Array(m);
  const rPlus = new Float64Array(m);
  const rMinus = new Float64Array(m);
  const rTrial = new Float64Array(m);
  const zTrial = new Float64Array(n);
  const J = new Float64Array(m * n);
  const JtJ = new Float64Array(n * n);
  const JtR = new Float64Array(n);
  const A = new Float64Array(n * n);
  const negJtR = new Float64Array(n);

  residualFn(z, r);
  let norms = residualNorms(r);
  let lambda = 1e-4;
  let iter = 0;

  while (iter < maxIter && norms.inf >= tol) {
    // 1. 中心有限差分计算 Jacobian J (m × n)
    for (let j = 0; j < n; j++) {
      const zj = z[j]!;
      const h = options.fdSteps?.[j] ?? Math.max(1e-6, Math.abs(zj) * 1e-6);
      z[j] = zj + h;
      residualFn(z, rPlus);
      z[j] = zj - h;
      residualFn(z, rMinus);
      z[j] = zj;
      const inv2h = 0.5 / h;
      for (let i = 0; i < m; i++) {
        J[i * n + j] = (rPlus[i]! - rMinus[i]!) * inv2h;
      }
    }

    // 2. 组装 J^T J 与 J^T r
    JtJ.fill(0);
    JtR.fill(0);
    for (let i = 0; i < m; i++) {
      const ri = r[i]!;
      const rowOff = i * n;
      for (let j = 0; j < n; j++) {
        const Jij = J[rowOff + j]!;
        JtR[j] = JtR[j]! + Jij * ri;
        for (let k = j; k < n; k++) {
          JtJ[j * n + k] = JtJ[j * n + k]! + Jij * J[rowOff + k]!;
        }
      }
    }
    for (let j = 0; j < n; j++) {
      for (let k = 0; k < j; k++) {
        JtJ[j * n + k] = JtJ[k * n + j]!;
      }
      negJtR[j] = -JtR[j]!;
    }

    // 3. LM 信任域试步循环
    let accepted = false;
    for (let sub = 0; sub < 12; sub++) {
      A.set(JtJ);
      for (let j = 0; j < n; j++) {
        const diag = Math.max(1.0, JtJ[j * n + j]!);
        A[j * n + j] = JtJ[j * n + j]! + lambda * diag;
      }

      let dz: Float64Array;
      try {
        dz = solveLinearSystem(A, negJtR, n);
      } catch {
        lambda *= 10;
        continue;
      }

      for (let j = 0; j < n; j++) {
        zTrial[j] = z[j]! + dz[j]!;
      }
      clampToBounds(zTrial, options.lowerBounds, options.upperBounds);

      residualFn(zTrial, rTrial);
      const trialNorms = residualNorms(rTrial);

      if (trialNorms.l2Sq < norms.l2Sq) {
        z.set(zTrial);
        r.set(rTrial);
        norms = trialNorms;
        lambda = Math.max(1e-12, lambda * 0.25);
        accepted = true;
        break;
      } else {
        lambda = Math.min(1e8, lambda * 8);
      }
    }

    iter++;
    if (!accepted) {
      break;
    }
  }

  return {
    converged: norms.inf < tol,
    iterations: iter,
    solution: z,
    residual: r,
    maxAbsResidual: norms.inf,
    residualL2: Math.sqrt(norms.l2Sq)
  };
}
