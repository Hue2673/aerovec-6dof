/**
 * 纯 TypeScript 稠密线性代数工具（专供配平器、线性化器与控制效能秩检验）。
 *
 * 包含：
 * 1. solveLinearSystem：列主元高斯消元求解 Ax = b；
 * 2. computeRealEigenvalues：Parlett-Reinsch 平衡 + Hessenberg 约化 + Francis 双步隐式 QR 迭代，
 *    如实求解一般非对称实矩阵的全部实特征值与共轭复特征值（绝不预设实根形态）；
 * 3. computeSymmetricEigenvaluesJacobi：对称矩阵 Jacobi 特征值分解；
 * 4. computeSingularValuesAndRank：基于 B^T B 的奇异值与数值秩计算。
 */

export interface ComplexNumber {
  readonly re: number;
  readonly im: number;
}

/**
 * 列主元高斯消元求解 n×n 线性方程组 A x = b（不修改输入矩阵）。
 */
export function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * n + col]!);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row * n + col]!);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = row;
      }
    }
    if (maxAbs <= 1e-18 || !Number.isFinite(maxAbs)) {
      throw new Error(`Singular matrix in solveLinearSystem at column ${col}`);
    }
    if (pivotRow !== col) {
      for (let j = col; j < n; j++) {
        const tmp = M[col * n + j]!;
        M[col * n + j] = M[pivotRow * n + j]!;
        M[pivotRow * n + j] = tmp;
      }
      const tmpRhs = rhs[col]!;
      rhs[col] = rhs[pivotRow]!;
      rhs[pivotRow] = tmpRhs;
    }

    const diag = M[col * n + col]!;
    for (let row = col + 1; row < n; row++) {
      const factor = M[row * n + col]! / diag;
      if (factor === 0) continue;
      M[row * n + col] = 0;
      for (let j = col + 1; j < n; j++) {
        M[row * n + j] = M[row * n + j]! - factor * M[col * n + j]!;
      }
      rhs[row] = rhs[row]! - factor * rhs[col]!;
    }
  }

  const x = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = rhs[row]!;
    for (let j = row + 1; j < n; j++) {
      sum -= M[row * n + j]! * x[j]!;
    }
    x[row] = sum / M[row * n + row]!;
  }
  return x;
}

/**
 * Parlett-Reinsch 矩阵平衡，改善非对称矩阵特征值求解条件数。
 */
function balanceMatrix(H: Float64Array, n: number): void {
  const radix = 2;
  const sqrdx = radix * radix;
  let converged = false;
  while (!converged) {
    converged = true;
    for (let i = 0; i < n; i++) {
      let r = 0;
      let c = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        c += Math.abs(H[j * n + i]!);
        r += Math.abs(H[i * n + j]!);
      }
      if (c > 0 && r > 0) {
        let g = r / radix;
        let f = 1;
        const s = c + r;
        while (c < g) {
          f *= radix;
          c *= sqrdx;
        }
        g = r * radix;
        while (c > g) {
          f /= radix;
          c /= sqrdx;
        }
        if ((c + r) / f < 0.95 * s) {
          converged = false;
          const invF = 1 / f;
          for (let j = 0; j < n; j++) H[i * n + j] = H[i * n + j]! * invF;
          for (let j = 0; j < n; j++) H[j * n + i] = H[j * n + i]! * f;
        }
      }
    }
  }
}

/**
 * Householder 相似变换将实矩阵约化为上 Hessenberg 形式。
 */
function reduceToUpperHessenberg(H: Float64Array, n: number): void {
  for (let k = 0; k < n - 2; k++) {
    let scale = 0;
    for (let i = k + 1; i < n; i++) {
      scale += Math.abs(H[i * n + k]!);
    }
    if (scale === 0) continue;

    let h = 0;
    const v = new Float64Array(n);
    for (let i = k + 1; i < n; i++) {
      const val = H[i * n + k]! / scale;
      v[i] = val;
      h += val * val;
    }
    let f = v[k + 1]!;
    const g = f >= 0 ? -Math.sqrt(h) : Math.sqrt(h);
    h -= f * g;
    v[k + 1] = f - g;

    // 左乘 (I - v v^T / h) 作用于行 k+1..n-1、列 k..n-1
    for (let j = k; j < n; j++) {
      let dot = 0;
      for (let i = k + 1; i < n; i++) {
        dot += v[i]! * H[i * n + j]!;
      }
      const coeff = dot / h;
      for (let i = k + 1; i < n; i++) {
        H[i * n + j] = H[i * n + j]! - coeff * v[i]!;
      }
    }

    // 右乘 (I - v v^T / h) 作用于行 0..n-1、列 k+1..n-1
    for (let i = 0; i < n; i++) {
      let dot = 0;
      for (let j = k + 1; j < n; j++) {
        dot += H[i * n + j]! * v[j]!;
      }
      const coeff = dot / h;
      for (let j = k + 1; j < n; j++) {
        H[i * n + j] = H[i * n + j]! - coeff * v[j]!;
      }
    }

    for (let i = k + 2; i < n; i++) {
      H[i * n + k] = 0;
    }
  }
}

/**
 * 求解任意实矩阵 A (n×n，行主序) 的全部实/复特征值（Francis 双步隐式 QR 算法）。
 */
export function computeRealEigenvalues(A: Float64Array, n: number): ComplexNumber[] {
  if (n === 0) return [];
  if (n === 1) return [{ re: A[0]!, im: 0 }];

  const H = new Float64Array(A);
  balanceMatrix(H, n);
  reduceToUpperHessenberg(H, n);

  const eps = 2.220446049250313e-16;
  let norm = 0;
  for (let i = 0; i < n; i++) {
    for (let j = Math.max(0, i - 1); j < n; j++) {
      norm += Math.abs(H[i * n + j]!);
    }
  }

  const eigs: ComplexNumber[] = [];
  let nn = n - 1;
  let tShift = 0;
  let totalIter = 0;
  const maxTotalIter = 60 * n;

  while (nn >= 0) {
    let iter = 0;
    let l: number;
    do {
      // 寻找单个可截断的次对角小元
      for (l = nn; l > 0; l--) {
        let s = Math.abs(H[(l - 1) * n + (l - 1)]!) + Math.abs(H[l * n + l]!);
        if (s === 0) s = norm;
        if (Math.abs(H[l * n + (l - 1)]!) <= eps * s) {
          H[l * n + (l - 1)] = 0;
          break;
        }
      }

      const x = H[nn * n + nn]!;
      if (l === nn) {
        // 1x1 实特征值收敛
        eigs.push({ re: x + tShift, im: 0 });
        nn--;
      } else {
        const y = H[(nn - 1) * n + (nn - 1)]!;
        const w = H[nn * n + (nn - 1)]! * H[(nn - 1) * n + nn]!;

        if (l === nn - 1) {
          // 2x2 块收敛：精确解析求根（可能是 2 个实根或 1 对共轭复根）
          const p = 0.5 * (y - x);
          const q = p * p + w;
          const z = Math.sqrt(Math.abs(q));
          const xShifted = x + tShift;
          if (q >= 0) {
            const zSigned = p >= 0 ? p + z : p - z;
            eigs.push({ re: xShifted + zSigned, im: 0 });
            eigs.push({ re: zSigned !== 0 ? xShifted - w / zSigned : xShifted + zSigned, im: 0 });
          } else {
            eigs.push({ re: xShifted + p, im: z });
            eigs.push({ re: xShifted + p, im: -z });
          }
          nn -= 2;
        } else {
          if (totalIter++ > maxTotalIter) {
            throw new Error(`QR eigenvalue iteration did not converge after ${maxTotalIter} steps`);
          }
          let xShift = x;
          let yShift = y;
          let wShift = w;
          if (iter === 10 || iter === 20) {
            // 例外移位打破对称循环
            tShift += x;
            for (let i = 0; i <= nn; i++) {
              H[i * n + i] = H[i * n + i]! - x;
            }
            const s = Math.abs(H[nn * n + (nn - 1)]!) + Math.abs(H[(nn - 1) * n + (nn - 2)]!);
            xShift = 0.75 * s;
            yShift = 0.75 * s;
            wShift = -0.4375 * s * s;
          }
          iter++;

          // 寻找连续两个小次对角元以缩短 Francis 双步起始行 m
          let m: number;
          let p = 0;
          let q = 0;
          let r = 0;
          for (m = nn - 2; m >= l; m--) {
            const z = H[m * n + m]!;
            const rTmp = xShift - z;
            const sTmp = yShift - z;
            p = (rTmp * sTmp - wShift) / H[(m + 1) * n + m]! + H[m * n + (m + 1)]!;
            q = H[(m + 1) * n + (m + 1)]! - z - rTmp - sTmp;
            r = H[(m + 2) * n + (m + 1)]!;
            const s = Math.abs(p) + Math.abs(q) + Math.abs(r);
            p /= s;
            q /= s;
            r /= s;
            if (m === l) break;
            const u = Math.abs(H[m * n + (m - 1)]!) * (Math.abs(q) + Math.abs(r));
            const v =
              Math.abs(p) *
              (Math.abs(H[(m - 1) * n + (m - 1)]!) +
                Math.abs(z) +
                Math.abs(H[(m + 1) * n + (m + 1)]!));
            if (u <= eps * v) break;
          }

          for (let i = m + 2; i <= nn; i++) {
            H[i * n + (i - 2)] = 0;
            if (i !== m + 2) {
              H[i * n + (i - 3)] = 0;
            }
          }

          // Francis 双步隐式 QR 追赶凸起
          for (let k = m; k <= nn - 1; k++) {
            if (k !== m) {
              p = H[k * n + (k - 1)]!;
              q = H[(k + 1) * n + (k - 1)]!;
              r = k !== nn - 1 ? H[(k + 2) * n + (k - 1)]! : 0;
              const xScale = Math.abs(p) + Math.abs(q) + Math.abs(r);
              if (xScale === 0) continue;
              p /= xScale;
              q /= xScale;
              r /= xScale;
            }
            const s = Math.sqrt(p * p + q * q + r * r) * (p >= 0 ? 1 : -1);
            if (s === 0) continue;
            if (k === m) {
              if (l !== m) {
                H[k * n + (k - 1)] = -H[k * n + (k - 1)]!;
              }
            } else {
              const xScale =
                Math.abs(H[k * n + (k - 1)]!) +
                Math.abs(H[(k + 1) * n + (k - 1)]!) +
                (k !== nn - 1 ? Math.abs(H[(k + 2) * n + (k - 1)]!) : 0);
              H[k * n + (k - 1)] = -s * xScale;
            }

            p += s;
            const x1 = p / s;
            const y1 = q / s;
            const z1 = r / s;
            q /= p;
            r /= p;

            // 行更新
            for (let j = k; j < n; j++) {
              let pRow = H[k * n + j]! + q * H[(k + 1) * n + j]!;
              if (k !== nn - 1) {
                pRow += r * H[(k + 2) * n + j]!;
                H[(k + 2) * n + j] = H[(k + 2) * n + j]! - pRow * z1;
              }
              H[(k + 1) * n + j] = H[(k + 1) * n + j]! - pRow * y1;
              H[k * n + j] = H[k * n + j]! - pRow * x1;
            }

            // 列更新
            const mmin = nn < k + 3 ? nn : k + 3;
            for (let i = 0; i <= mmin; i++) {
              let pCol = x1 * H[i * n + k]! + y1 * H[i * n + (k + 1)]!;
              if (k !== nn - 1) {
                pCol += z1 * H[i * n + (k + 2)]!;
                H[i * n + (k + 2)] = H[i * n + (k + 2)]! - pCol * r;
              }
              H[i * n + (k + 1)] = H[i * n + (k + 1)]! - pCol * q;
              H[i * n + k] = H[i * n + k]! - pCol;
            }
          }
        }
      }
    } while (l < nn - 1);
  }

  return eigs;
}

/**
 * 实对称矩阵 Jacobi 特征值求解（按降序返回特征值），用于精准计算矩阵奇异值与秩。
 */
export function computeSymmetricEigenvaluesJacobi(A: Float64Array, n: number): Float64Array {
  const S = new Float64Array(A);
  let maxDiag = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(S[i * n + i]!);
    if (d > maxDiag) maxDiag = d;
  }
  const offTol = 1e-15 * Math.max(1, maxDiag);
  const maxSweeps = 100 * n * n + 50;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let p = 0;
    let q = 1;
    let maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const v = Math.abs(S[i * n + j]!);
        if (v > maxOff) {
          maxOff = v;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff <= offTol) break;

    const app = S[p * n + p]!;
    const aqq = S[q * n + q]!;
    const apq = S[p * n + q]!;
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    S[p * n + p] = app - t * apq;
    S[q * n + q] = aqq + t * apq;
    S[p * n + q] = 0;
    S[q * n + p] = 0;

    for (let k = 0; k < n; k++) {
      if (k === p || k === q) continue;
      const akp = S[k * n + p]!;
      const akq = S[k * n + q]!;
      const newKp = c * akp - s * akq;
      const newKq = s * akp + c * akq;
      S[k * n + p] = newKp;
      S[p * n + k] = newKp;
      S[k * n + q] = newKq;
      S[q * n + k] = newKq;
    }
  }

  const vals = new Float64Array(n);
  for (let i = 0; i < n; i++) vals[i] = S[i * n + i]!;
  vals.sort((a, b) => b - a);
  return vals;
}

/**
 * 计算任意 m×n 矩阵 B 的奇异值列表（降序）及数值秩。
 * 采用单边 Jacobi SVD（直接对缩放后的 B 或 B^T 做列正交旋转，不形成 B^T B），
 * 避免法方程平方条件数导致的零奇异值精度损失（满机器精度 ~1e-15）。
 */
export function computeSingularValuesAndRank(
  B: Float64Array,
  rows: number,
  cols: number,
  relTol = 1e-10
): { singularValues: Float64Array; rank: number } {
  const k = Math.min(rows, cols);
  if (k === 0) return { singularValues: new Float64Array(0), rank: 0 };

  let maxAbs = 0;
  for (let i = 0; i < rows * cols; i++) {
    const a = Math.abs(B[i]!);
    if (a > maxAbs) maxAbs = a;
  }
  if (maxAbs === 0) {
    return { singularValues: new Float64Array(k), rank: 0 };
  }

  // 构造 m >= n 的工作矩阵 W（按列主序存储 col * m + row 以利于列正交旋转）
  const transpose = rows < cols;
  const m = transpose ? cols : rows;
  const n = transpose ? rows : cols;
  const W = new Float64Array(m * n);
  const invScale = 1 / maxAbs;
  if (!transpose) {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        W[c * m + r] = B[r * cols + c]! * invScale;
      }
    }
  } else {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        W[r * m + c] = B[r * cols + c]! * invScale;
      }
    }
  }

  // 单边 Jacobi 列正交化（Hestenes 方法）
  const maxSweeps = 40;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let rotated = false;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        const pOff = p * m;
        const qOff = q * m;
        for (let i = 0; i < m; i++) {
          const wp = W[pOff + i]!;
          const wq = W[qOff + i]!;
          alpha += wp * wp;
          beta += wq * wq;
          gamma += wp * wq;
        }
        const denom = Math.sqrt(alpha * beta);
        if (denom <= 1e-30 || Math.abs(gamma) <= 1e-15 * denom) continue;

        rotated = true;
        const zeta = (beta - alpha) / (2 * gamma);
        const t =
          zeta >= 0
            ? 1 / (zeta + Math.sqrt(1 + zeta * zeta))
            : -1 / (-zeta + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        for (let i = 0; i < m; i++) {
          const wp = W[pOff + i]!;
          const wq = W[qOff + i]!;
          W[pOff + i] = c * wp - s * wq;
          W[qOff + i] = s * wp + c * wq;
        }
      }
    }
    if (!rotated) break;
  }

  const sv = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    let normSq = 0;
    const cOff = c * m;
    for (let i = 0; i < m; i++) {
      const v = W[cOff + i]!;
      normSq += v * v;
    }
    sv[c] = Math.sqrt(normSq) * maxAbs;
  }
  sv.sort((a, b) => b - a);

  const threshold = Math.max(1e-15, (sv[0] ?? 0) * relTol);
  let rank = 0;
  for (let i = 0; i < n; i++) {
    if (sv[i]! > threshold) rank++;
  }
  return { singularValues: sv, rank };
}
