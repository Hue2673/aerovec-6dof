/**
 * 零堆分配四元数原地运算库。
 * 强制符号消歧：四元数记为 q_att = [q0, q1, q2, q3]（标量 q0 在前），
 * 与俯仰角速率 q 及机体系 Z 速度 w 严格区分。
 *
 * 物理含义：q_att 表示从 NED 世界系到 FRD 机体系的姿态，
 * 其对应方向余弦矩阵 R_{b->e} 将机体系向量旋转到世界系：v_e = R_{b->e}(q_att) * v_b。
 */

export type Quat = Float64Array;

export function createQuat(q0 = 1, q1 = 0, q2 = 0, q3 = 0): Quat {
  const qAtt = new Float64Array(4);
  qAtt[0] = q0;
  qAtt[1] = q1;
  qAtt[2] = q2;
  qAtt[3] = q3;
  return qAtt;
}

export function quatSetIdentity(out: Float64Array, o = 0): void {
  out[o] = 1;
  out[o + 1] = 0;
  out[o + 2] = 0;
  out[o + 3] = 0;
}

export function quatCopy(out: Float64Array, src: Float64Array, outOff = 0, srcOff = 0): void {
  out[outOff] = src[srcOff]!;
  out[outOff + 1] = src[srcOff + 1]!;
  out[outOff + 2] = src[srcOff + 2]!;
  out[outOff + 3] = src[srcOff + 3]!;
}

export function quatNormalize(out: Float64Array, src: Float64Array, outOff = 0, srcOff = 0): number {
  const q0 = src[srcOff]!;
  const q1 = src[srcOff + 1]!;
  const q2 = src[srcOff + 2]!;
  const q3 = src[srcOff + 3]!;
  const norm = Math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
  if (norm <= 1e-30 || !Number.isFinite(norm)) {
    throw new Error(`Degenerate quaternion norm: ${norm}`);
  }
  const inv = 1 / norm;
  out[outOff] = q0 * inv;
  out[outOff + 1] = q1 * inv;
  out[outOff + 2] = q2 * inv;
  out[outOff + 3] = q3 * inv;
  return norm;
}

/**
 * 哈密顿四元数乘法 out = a ⊗ b（安全支持 out 与 a/b 重叠）。
 */
export function quatMul(
  out: Float64Array,
  a: Float64Array,
  b: Float64Array,
  outOff = 0,
  aOff = 0,
  bOff = 0
): void {
  const a0 = a[aOff]!, a1 = a[aOff + 1]!, a2 = a[aOff + 2]!, a3 = a[aOff + 3]!;
  const b0 = b[bOff]!, b1 = b[bOff + 1]!, b2 = b[bOff + 2]!, b3 = b[bOff + 3]!;

  out[outOff] = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3;
  out[outOff + 1] = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2;
  out[outOff + 2] = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1;
  out[outOff + 3] = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0;
}

/**
 * 四元数运动学导数：
 * q_dot = 0.5 * q_att ⊗ [0, p, q, r]^T
 */
export function quatDerivative(
  out: Float64Array,
  qAtt: Float64Array,
  omegaBody: Float64Array,
  outOff = 0,
  qOff = 0,
  wOff = 0
): void {
  const q0 = qAtt[qOff]!;
  const q1 = qAtt[qOff + 1]!;
  const q2 = qAtt[qOff + 2]!;
  const q3 = qAtt[qOff + 3]!;
  const p = omegaBody[wOff]!;
  const qRate = omegaBody[wOff + 1]!;
  const r = omegaBody[wOff + 2]!;

  out[outOff] = 0.5 * (-q1 * p - q2 * qRate - q3 * r);
  out[outOff + 1] = 0.5 * (q0 * p + q2 * r - q3 * qRate);
  out[outOff + 2] = 0.5 * (q0 * qRate - q1 * r + q3 * p);
  out[outOff + 3] = 0.5 * (q0 * r + q1 * qRate - q2 * p);
}

/**
 * 由四元数 q_att 生成方向余弦矩阵 R_{b->e}（FRD 机体系 -> NED 世界系）。
 * 对应矩阵元素严格满足 v_e = R_{b->e} * v_b，且为正交旋转矩阵。
 */
export function quatToBodyToNedMat3(
  outMat: Float64Array,
  qAtt: Float64Array,
  mOff = 0,
  qOff = 0
): void {
  const q0 = qAtt[qOff]!;
  const q1 = qAtt[qOff + 1]!;
  const q2 = qAtt[qOff + 2]!;
  const q3 = qAtt[qOff + 3]!;

  const q00 = q0 * q0;
  const q11 = q1 * q1;
  const q22 = q2 * q2;
  const q33 = q3 * q3;
  const q01 = q0 * q1;
  const q02 = q0 * q2;
  const q03 = q0 * q3;
  const q12 = q1 * q2;
  const q13 = q1 * q3;
  const q23 = q2 * q3;

  outMat[mOff] = q00 + q11 - q22 - q33;
  outMat[mOff + 1] = 2 * (q12 - q03);
  outMat[mOff + 2] = 2 * (q13 + q02);

  outMat[mOff + 3] = 2 * (q12 + q03);
  outMat[mOff + 4] = q00 - q11 + q22 - q33;
  outMat[mOff + 5] = 2 * (q23 - q01);

  outMat[mOff + 6] = 2 * (q13 - q02);
  outMat[mOff + 7] = 2 * (q23 + q01);
  outMat[mOff + 8] = q00 - q11 - q22 + q33;
}

/**
 * 直接用单位四元数旋转向量：v_e = R_{b->e}(q_att) * v_b（支持 out 与 v 重叠）。
 */
export function quatRotateBodyToNed(
  out: Float64Array,
  qAtt: Float64Array,
  vBody: Float64Array,
  outOff = 0,
  qOff = 0,
  vOff = 0
): void {
  const q0 = qAtt[qOff]!;
  const q1 = qAtt[qOff + 1]!;
  const q2 = qAtt[qOff + 2]!;
  const q3 = qAtt[qOff + 3]!;
  const vx = vBody[vOff]!;
  const vy = vBody[vOff + 1]!;
  const vz = vBody[vOff + 2]!;

  // t = 2 * (q_vec × v)
  const tx = 2 * (q2 * vz - q3 * vy);
  const ty = 2 * (q3 * vx - q1 * vz);
  const tz = 2 * (q1 * vy - q2 * vx);

  // v' = v + q0 * t + q_vec × t
  out[outOff] = vx + q0 * tx + (q2 * tz - q3 * ty);
  out[outOff + 1] = vy + q0 * ty + (q3 * tx - q1 * tz);
  out[outOff + 2] = vz + q0 * tz + (q1 * ty - q2 * tx);
}

/**
 * 直接用单位四元数逆旋转向量：v_b = R_{e->b}(q_att) * v_e（支持 out 与 v 重叠）。
 */
export function quatRotateNedToBody(
  out: Float64Array,
  qAtt: Float64Array,
  vNed: Float64Array,
  outOff = 0,
  qOff = 0,
  vOff = 0
): void {
  const q0 = qAtt[qOff]!;
  const q1 = -qAtt[qOff + 1]!;
  const q2 = -qAtt[qOff + 2]!;
  const q3 = -qAtt[qOff + 3]!;
  const vx = vNed[vOff]!;
  const vy = vNed[vOff + 1]!;
  const vz = vNed[vOff + 2]!;

  const tx = 2 * (q2 * vz - q3 * vy);
  const ty = 2 * (q3 * vx - q1 * vz);
  const tz = 2 * (q1 * vy - q2 * vx);

  out[outOff] = vx + q0 * tx + (q2 * tz - q3 * ty);
  out[outOff + 1] = vy + q0 * ty + (q3 * tx - q1 * tz);
  out[outOff + 2] = vz + q0 * tz + (q1 * ty - q2 * tx);
}

/**
 * 由航空标准 3-2-1 (ZYX) 欧拉角构造姿态四元数：
 * 先绕 NED Z 轴偏航 psi，再绕新 Y 轴俯仰 theta，最后绕机体 X 轴滚转 phi。
 */
export function quatFromEulerZYX(
  out: Float64Array,
  phi: number,
  theta: number,
  psi: number,
  o = 0
): void {
  const halfPhi = 0.5 * phi;
  const halfTheta = 0.5 * theta;
  const halfPsi = 0.5 * psi;

  const cPhi = Math.cos(halfPhi);
  const sPhi = Math.sin(halfPhi);
  const cTheta = Math.cos(halfTheta);
  const sTheta = Math.sin(halfTheta);
  const cPsi = Math.cos(halfPsi);
  const sPsi = Math.sin(halfPsi);

  out[o] = cPhi * cTheta * cPsi + sPhi * sTheta * sPsi;
  out[o + 1] = sPhi * cTheta * cPsi - cPhi * sTheta * sPsi;
  out[o + 2] = cPhi * sTheta * cPsi + sPhi * cTheta * sPsi;
  out[o + 3] = cPhi * cTheta * sPsi - sPhi * sTheta * cPsi;
}

/**
 * 由单位四元数提取航空标准 3-2-1 (ZYX) 欧拉角，输出至 out = [phi, theta, psi]。
 */
export function quatToEulerZYX(
  outEuler: Float64Array,
  qAtt: Float64Array,
  outOff = 0,
  qOff = 0
): void {
  const q0 = qAtt[qOff]!;
  const q1 = qAtt[qOff + 1]!;
  const q2 = qAtt[qOff + 2]!;
  const q3 = qAtt[qOff + 3]!;

  const sinTheta = 2 * (q0 * q2 - q3 * q1);
  const clampedSin = sinTheta > 1 ? 1 : sinTheta < -1 ? -1 : sinTheta;
  const theta = Math.asin(clampedSin);

  const phi = Math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2));
  const psi = Math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3));

  outEuler[outOff] = phi;
  outEuler[outOff + 1] = theta;
  outEuler[outOff + 2] = psi;
}
