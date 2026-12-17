/**
 * 零堆分配三维向量原地运算库（基于 Float64Array）。
 * 所有函数均直接读写调用方预分配的缓冲区，可选偏移量支持从连续状态向量中直接切片运算。
 */

export type Vec3 = Float64Array;

export function createVec3(x = 0, y = 0, z = 0): Vec3 {
  const v = new Float64Array(3);
  v[0] = x;
  v[1] = y;
  v[2] = z;
  return v;
}

export function vec3Set(out: Float64Array, x: number, y: number, z: number, o = 0): void {
  out[o] = x;
  out[o + 1] = y;
  out[o + 2] = z;
}

export function vec3Copy(out: Float64Array, src: Float64Array, outOff = 0, srcOff = 0): void {
  out[outOff] = src[srcOff]!;
  out[outOff + 1] = src[srcOff + 1]!;
  out[outOff + 2] = src[srcOff + 2]!;
}

export function vec3Zero(out: Float64Array, o = 0): void {
  out[o] = 0;
  out[o + 1] = 0;
  out[o + 2] = 0;
}

export function vec3Add(
  out: Float64Array,
  a: Float64Array,
  b: Float64Array,
  outOff = 0,
  aOff = 0,
  bOff = 0
): void {
  out[outOff] = a[aOff]! + b[bOff]!;
  out[outOff + 1] = a[aOff + 1]! + b[bOff + 1]!;
  out[outOff + 2] = a[aOff + 2]! + b[bOff + 2]!;
}

export function vec3Sub(
  out: Float64Array,
  a: Float64Array,
  b: Float64Array,
  outOff = 0,
  aOff = 0,
  bOff = 0
): void {
  out[outOff] = a[aOff]! - b[bOff]!;
  out[outOff + 1] = a[aOff + 1]! - b[bOff + 1]!;
  out[outOff + 2] = a[aOff + 2]! - b[bOff + 2]!;
}

export function vec3Scale(
  out: Float64Array,
  a: Float64Array,
  s: number,
  outOff = 0,
  aOff = 0
): void {
  out[outOff] = a[aOff]! * s;
  out[outOff + 1] = a[aOff + 1]! * s;
  out[outOff + 2] = a[aOff + 2]! * s;
}

export function vec3AddScaled(
  out: Float64Array,
  a: Float64Array,
  b: Float64Array,
  s: number,
  outOff = 0,
  aOff = 0,
  bOff = 0
): void {
  out[outOff] = a[aOff]! + b[bOff]! * s;
  out[outOff + 1] = a[aOff + 1]! + b[bOff + 1]! * s;
  out[outOff + 2] = a[aOff + 2]! + b[bOff + 2]! * s;
}

export function vec3Dot(a: Float64Array, b: Float64Array, aOff = 0, bOff = 0): number {
  return (
    a[aOff]! * b[bOff]! +
    a[aOff + 1]! * b[bOff + 1]! +
    a[aOff + 2]! * b[bOff + 2]!
  );
}

/**
 * 叉积 out = a × b（安全支持 out 与 a 或 b 别名重叠）。
 */
export function vec3Cross(
  out: Float64Array,
  a: Float64Array,
  b: Float64Array,
  outOff = 0,
  aOff = 0,
  bOff = 0
): void {
  const ax = a[aOff]!;
  const ay = a[aOff + 1]!;
  const az = a[aOff + 2]!;
  const bx = b[bOff]!;
  const by = b[bOff + 1]!;
  const bz = b[bOff + 2]!;
  out[outOff] = ay * bz - az * by;
  out[outOff + 1] = az * bx - ax * bz;
  out[outOff + 2] = ax * by - ay * bx;
}

export function vec3NormSq(a: Float64Array, aOff = 0): number {
  const x = a[aOff]!;
  const y = a[aOff + 1]!;
  const z = a[aOff + 2]!;
  return x * x + y * y + z * z;
}

export function vec3Norm(a: Float64Array, aOff = 0): number {
  return Math.sqrt(vec3NormSq(a, aOff));
}

export function vec3Normalize(out: Float64Array, a: Float64Array, outOff = 0, aOff = 0): number {
  const n = vec3Norm(a, aOff);
  if (n > 0) {
    const inv = 1 / n;
    out[outOff] = a[aOff]! * inv;
    out[outOff + 1] = a[aOff + 1]! * inv;
    out[outOff + 2] = a[aOff + 2]! * inv;
  } else {
    out[outOff] = 0;
    out[outOff + 1] = 0;
    out[outOff + 2] = 0;
  }
  return n;
}
