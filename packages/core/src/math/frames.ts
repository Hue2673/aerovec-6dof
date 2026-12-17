/**
 * 航空标准坐标系变换工具（FRD 机体系 / Stability 稳定轴 / Wind 气流轴 / NED 世界系）。
 * 零堆分配原地写入。
 */

export interface AirDataView {
  /** 真空速 V (m/s) */
  airspeed: number;
  /** 迎角 alpha (rad) */
  alpha: number;
  /** 侧滑角 beta (rad) */
  beta: number;
}

/**
 * 由相对空气的机体系速度 v_air_body = [u_a, v_a, w_a] 计算 (V, alpha, beta)。
 * 严格零速保护：当 V < eps 时 alpha = 0, beta = 0，但 airspeed 返回真实模长 V。
 */
export function computeAirData(
  out: AirDataView,
  vAirBody: Float64Array,
  vOff = 0,
  eps = 1e-9
): void {
  const u = vAirBody[vOff]!;
  const v = vAirBody[vOff + 1]!;
  const w = vAirBody[vOff + 2]!;
  const V = Math.sqrt(u * u + v * v + w * w);
  out.airspeed = V;
  if (V < eps) {
    out.alpha = 0;
    out.beta = 0;
    return;
  }
  out.alpha = Math.atan2(w, u);
  const sinBeta = v / V;
  out.beta = Math.asin(sinBeta > 1 ? 1 : sinBeta < -1 ? -1 : sinBeta);
}

/**
 * 稳定轴向量 -> FRD 机体系向量（绕机体 Y 轴旋转 -alpha）：
 * x_b = x_s * cos(alpha) - z_s * sin(alpha)
 * y_b = y_s
 * z_b = x_s * sin(alpha) + z_s * cos(alpha)
 * 验证：若阻力沿 -x_s、升力沿 -z_s，则 F_xb = -D cos(alpha) + L sin(alpha)，F_zb = -D sin(alpha) - L cos(alpha)。
 */
export function stabilityToBody(
  out: Float64Array,
  vStab: Float64Array,
  alpha: number,
  outOff = 0,
  sOff = 0
): void {
  const c = Math.cos(alpha);
  const s = Math.sin(alpha);
  const xs = vStab[sOff]!;
  const ys = vStab[sOff + 1]!;
  const zs = vStab[sOff + 2]!;
  out[outOff] = xs * c - zs * s;
  out[outOff + 1] = ys;
  out[outOff + 2] = xs * s + zs * c;
}

/**
 * FRD 机体系向量 -> 稳定轴向量（stabilityToBody 的精确逆变换）。
 */
export function bodyToStability(
  out: Float64Array,
  vBody: Float64Array,
  alpha: number,
  outOff = 0,
  bOff = 0
): void {
  const c = Math.cos(alpha);
  const s = Math.sin(alpha);
  const xb = vBody[bOff]!;
  const yb = vBody[bOff + 1]!;
  const zb = vBody[bOff + 2]!;
  out[outOff] = xb * c + zb * s;
  out[outOff + 1] = yb;
  out[outOff + 2] = -xb * s + zb * c;
}

/**
 * 气流轴（Wind）向量 -> FRD 机体系向量：
 * Wind -> Stability（绕 Z 旋转 -beta），再 Stability -> Body（绕 Y 旋转 -alpha）。
 * 检验：若气流轴速度 v_w = [V, 0, 0]^T，
 * 则 v_s = [V cos(beta), V sin(beta), 0]^T，
 * v_b = [V cos(alpha) cos(beta), V sin(beta), V sin(alpha) cos(beta)]^T。
 */
export function windToBody(
  out: Float64Array,
  vWind: Float64Array,
  alpha: number,
  beta: number,
  outOff = 0,
  wOff = 0
): void {
  const ca = Math.cos(alpha);
  const sa = Math.sin(alpha);
  const cb = Math.cos(beta);
  const sb = Math.sin(beta);

  const xw = vWind[wOff]!;
  const yw = vWind[wOff + 1]!;
  const zw = vWind[wOff + 2]!;

  // Wind -> Stability
  const xs = xw * cb - yw * sb;
  const ys = xw * sb + yw * cb;
  const zs = zw;

  // Stability -> Body
  out[outOff] = xs * ca - zs * sa;
  out[outOff + 1] = ys;
  out[outOff + 2] = xs * sa + zs * ca;
}

/**
 * FRD 机体系向量 -> 气流轴（Wind）向量（windToBody 的精确逆变换）。
 */
export function bodyToWind(
  out: Float64Array,
  vBody: Float64Array,
  alpha: number,
  beta: number,
  outOff = 0,
  bOff = 0
): void {
  const ca = Math.cos(alpha);
  const sa = Math.sin(alpha);
  const cb = Math.cos(beta);
  const sb = Math.sin(beta);

  const xb = vBody[bOff]!;
  const yb = vBody[bOff + 1]!;
  const zb = vBody[bOff + 2]!;

  // Body -> Stability
  const xs = xb * ca + zb * sa;
  const ys = yb;
  const zs = -xb * sa + zb * ca;

  // Stability -> Wind
  out[outOff] = xs * cb + ys * sb;
  out[outOff + 1] = -xs * sb + ys * cb;
  out[outOff + 2] = zs;
}
