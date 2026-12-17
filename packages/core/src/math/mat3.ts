/**
 * 零堆分配 3x3 矩阵原地运算库（行主序 Float64Array(9)）。
 * 索引约定：m[r * 3 + c]，即 [m00, m01, m02, m10, m11, m12, m20, m21, m22]。
 */

export type Mat3 = Float64Array;

export function createMat3(): Mat3 {
  return new Float64Array(9);
}

export function mat3Identity(out: Float64Array, o = 0): void {
  out[o] = 1;
  out[o + 1] = 0;
  out[o + 2] = 0;
  out[o + 3] = 0;
  out[o + 4] = 1;
  out[o + 5] = 0;
  out[o + 6] = 0;
  out[o + 7] = 0;
  out[o + 8] = 1;
}

export function mat3Zero(out: Float64Array, o = 0): void {
  for (let i = 0; i < 9; i++) {
    out[o + i] = 0;
  }
}

export function mat3Copy(out: Float64Array, src: Float64Array, outOff = 0, srcOff = 0): void {
  for (let i = 0; i < 9; i++) {
    out[outOff + i] = src[srcOff + i]!;
  }
}

/**
 * 矩阵乘向量 out = M * v（支持 out 与 v 重叠）。
 */
export function mat3MulVec(
  out: Float64Array,
  m: Float64Array,
  v: Float64Array,
  outOff = 0,
  mOff = 0,
  vOff = 0
): void {
  const vx = v[vOff]!;
  const vy = v[vOff + 1]!;
  const vz = v[vOff + 2]!;
  out[outOff] = m[mOff]! * vx + m[mOff + 1]! * vy + m[mOff + 2]! * vz;
  out[outOff + 1] = m[mOff + 3]! * vx + m[mOff + 4]! * vy + m[mOff + 5]! * vz;
  out[outOff + 2] = m[mOff + 6]! * vx + m[mOff + 7]! * vy + m[mOff + 8]! * vz;
}

/**
 * 转置矩阵乘向量 out = M^T * v（支持 out 与 v 重叠）。
 */
export function mat3TransposeMulVec(
  out: Float64Array,
  m: Float64Array,
  v: Float64Array,
  outOff = 0,
  mOff = 0,
  vOff = 0
): void {
  const vx = v[vOff]!;
  const vy = v[vOff + 1]!;
  const vz = v[vOff + 2]!;
  out[outOff] = m[mOff]! * vx + m[mOff + 3]! * vy + m[mOff + 6]! * vz;
  out[outOff + 1] = m[mOff + 1]! * vx + m[mOff + 4]! * vy + m[mOff + 7]! * vz;
  out[outOff + 2] = m[mOff + 2]! * vx + m[mOff + 5]! * vy + m[mOff + 8]! * vz;
}

/**
 * 矩阵乘矩阵 out = A * B（安全支持 out 与 A/B 重叠）。
 */
export function mat3Mul(
  out: Float64Array,
  a: Float64Array,
  b: Float64Array,
  outOff = 0,
  aOff = 0,
  bOff = 0
): void {
  const a00 = a[aOff]!, a01 = a[aOff + 1]!, a02 = a[aOff + 2]!;
  const a10 = a[aOff + 3]!, a11 = a[aOff + 4]!, a12 = a[aOff + 5]!;
  const a20 = a[aOff + 6]!, a21 = a[aOff + 7]!, a22 = a[aOff + 8]!;

  const b00 = b[bOff]!, b01 = b[bOff + 1]!, b02 = b[bOff + 2]!;
  const b10 = b[bOff + 3]!, b11 = b[bOff + 4]!, b12 = b[bOff + 5]!;
  const b20 = b[bOff + 6]!, b21 = b[bOff + 7]!, b22 = b[bOff + 8]!;

  out[outOff] = a00 * b00 + a01 * b10 + a02 * b20;
  out[outOff + 1] = a00 * b01 + a01 * b11 + a02 * b21;
  out[outOff + 2] = a00 * b02 + a01 * b12 + a02 * b22;

  out[outOff + 3] = a10 * b00 + a11 * b10 + a12 * b20;
  out[outOff + 4] = a10 * b01 + a11 * b11 + a12 * b21;
  out[outOff + 5] = a10 * b02 + a11 * b12 + a12 * b22;

  out[outOff + 6] = a20 * b00 + a21 * b10 + a22 * b20;
  out[outOff + 7] = a20 * b01 + a21 * b11 + a22 * b21;
  out[outOff + 8] = a20 * b02 + a21 * b12 + a22 * b22;
}

export function mat3Transpose(out: Float64Array, m: Float64Array, outOff = 0, mOff = 0): void {
  const m00 = m[mOff]!, m01 = m[mOff + 1]!, m02 = m[mOff + 2]!;
  const m10 = m[mOff + 3]!, m11 = m[mOff + 4]!, m12 = m[mOff + 5]!;
  const m20 = m[mOff + 6]!, m21 = m[mOff + 7]!, m22 = m[mOff + 8]!;
  out[outOff] = m00;
  out[outOff + 1] = m10;
  out[outOff + 2] = m20;
  out[outOff + 3] = m01;
  out[outOff + 4] = m11;
  out[outOff + 5] = m21;
  out[outOff + 6] = m02;
  out[outOff + 7] = m12;
  out[outOff + 8] = m22;
}

export function mat3Det(m: Float64Array, mOff = 0): number {
  const m00 = m[mOff]!, m01 = m[mOff + 1]!, m02 = m[mOff + 2]!;
  const m10 = m[mOff + 3]!, m11 = m[mOff + 4]!, m12 = m[mOff + 5]!;
  const m20 = m[mOff + 6]!, m21 = m[mOff + 7]!, m22 = m[mOff + 8]!;
  return (
    m00 * (m11 * m22 - m12 * m21) -
    m01 * (m10 * m22 - m12 * m20) +
    m02 * (m10 * m21 - m11 * m20)
  );
}

/**
 * 3x3 解析逆矩阵（支持 out 与 m 重叠）。
 * 返回行列式值；若 |det| <= 1e-30 则抛出奇异矩阵异常，绝不静默返回 NaN。
 */
export function mat3Invert(out: Float64Array, m: Float64Array, outOff = 0, mOff = 0): number {
  const m00 = m[mOff]!, m01 = m[mOff + 1]!, m02 = m[mOff + 2]!;
  const m10 = m[mOff + 3]!, m11 = m[mOff + 4]!, m12 = m[mOff + 5]!;
  const m20 = m[mOff + 6]!, m21 = m[mOff + 7]!, m22 = m[mOff + 8]!;

  const c00 = m11 * m22 - m12 * m21;
  const c01 = m12 * m20 - m10 * m22;
  const c02 = m10 * m21 - m11 * m20;

  const det = m00 * c00 + m01 * c01 + m02 * c02;
  if (Math.abs(det) <= 1e-30 || !Number.isFinite(det)) {
    throw new Error(`Singular or non-finite 3x3 matrix in mat3Invert (det=${det})`);
  }

  const invDet = 1 / det;
  out[outOff] = c00 * invDet;
  out[outOff + 1] = (m02 * m21 - m01 * m22) * invDet;
  out[outOff + 2] = (m01 * m12 - m02 * m11) * invDet;

  out[outOff + 3] = c01 * invDet;
  out[outOff + 4] = (m00 * m22 - m02 * m20) * invDet;
  out[outOff + 5] = (m02 * m10 - m00 * m12) * invDet;

  out[outOff + 6] = c02 * invDet;
  out[outOff + 7] = (m01 * m20 - m00 * m21) * invDet;
  out[outOff + 8] = (m00 * m11 - m01 * m10) * invDet;

  return det;
}
