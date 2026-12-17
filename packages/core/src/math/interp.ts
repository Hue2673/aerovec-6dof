/**
 * Hunt 区间缓存查找与多维（1D/2D/3D/4D）线性插值库 + 内侧过渡带 Hermite 权重函数。
 * 严格遵循“表外钳位边界值，绝不做表外线性外推”的工程安全原则；
 * 热路径完全基于预分配 Int32Array 光标与 Float64Array 数据表，零堆分配。
 */

export interface HuntCursor {
  readonly indices: Int32Array;
}

export function createHuntCursor(dims: number): HuntCursor {
  return { indices: new Int32Array(dims) };
}

/**
 * Numerical Recipes Hunt 区间搜索（严格递增数组 grid，返回满足 grid[lo] <= x <= grid[lo+1] 的左端索引）。
 * 对于单点网格（n === 1），返回 0。
 * 越界时钳位至 [0, n - 2] 供上层插值将权重 t 钳位在 [0, 1]（绝不外推）。
 */
export function huntIndex(grid: Float64Array, x: number, guess: number): number {
  const n = grid.length;
  if (n <= 1) return 0;
  if (x <= grid[0]!) return 0;
  if (x >= grid[n - 1]!) return n - 2;

  let jlo = guess;
  if (jlo < 0 || jlo >= n - 1) {
    // 非法猜测时直接二分
    jlo = 0;
    let jhi = n - 1;
    while (jhi - jlo > 1) {
      const jm = (jhi + jlo) >> 1;
      if (x >= grid[jm]!) {
        jlo = jm;
      } else {
        jhi = jm;
      }
    }
    return jlo;
  }

  let inc = 1;
  let jhi: number;
  if (x >= grid[jlo]!) {
    if (x <= grid[jlo + 1]!) return jlo;
    jhi = jlo + 1;
    while (x > grid[jhi]!) {
      jlo = jhi;
      inc += inc;
      jhi = jlo + inc;
      if (jhi >= n - 1) {
        jhi = n - 1;
        break;
      }
    }
  } else {
    jhi = jlo;
    jlo = jhi - 1;
    while (x < grid[jlo]!) {
      jhi = jlo;
      inc += inc;
      jlo = jhi - inc;
      if (jlo <= 0) {
        jlo = 0;
        break;
      }
    }
  }

  while (jhi - jlo > 1) {
    const jm = (jhi + jlo) >> 1;
    if (x >= grid[jm]!) {
      jlo = jm;
    } else {
      jhi = jm;
    }
  }
  return jlo;
}

function clamp01(t: number): number {
  return t <= 0 ? 0 : t >= 1 ? 1 : t;
}

function axisFrac(grid: Float64Array, idx: number, x: number): number {
  if (grid.length <= 1) return 0;
  const x0 = grid[idx]!;
  const x1 = grid[idx + 1]!;
  const span = x1 - x0;
  if (span <= 0) return 0;
  return clamp01((x - x0) / span);
}

/** 1D 查表（严格禁止表外外推） */
export function interp1D(
  grid0: Float64Array,
  values: Float64Array,
  x0: number,
  cursor?: HuntCursor,
  cursorOffset = 0
): number {
  if (grid0.length === 1) return values[0]!;
  const guess = cursor ? cursor.indices[cursorOffset]! : 0;
  const i0 = huntIndex(grid0, x0, guess);
  if (cursor) cursor.indices[cursorOffset] = i0;
  const t0 = axisFrac(grid0, i0, x0);
  const v0 = values[i0]!;
  const v1 = values[i0 + 1]!;
  return v0 + (v1 - v0) * t0;
}

/** 2D 查表（行主序：idx = i0 * n1 + i1） */
export function interp2D(
  grid0: Float64Array,
  grid1: Float64Array,
  values: Float64Array,
  x0: number,
  x1: number,
  cursor?: HuntCursor,
  cursorOffset = 0
): number {
  const n1 = grid1.length;
  const i0 = huntIndex(grid0, x0, cursor ? cursor.indices[cursorOffset]! : 0);
  const i1 = huntIndex(grid1, x1, cursor ? cursor.indices[cursorOffset + 1]! : 0);
  if (cursor) {
    cursor.indices[cursorOffset] = i0;
    cursor.indices[cursorOffset + 1] = i1;
  }

  const t0 = axisFrac(grid0, i0, x0);
  const t1 = axisFrac(grid1, i1, x1);

  const i0Next = grid0.length > 1 ? i0 + 1 : i0;
  const i1Next = n1 > 1 ? i1 + 1 : i1;

  const r0 = i0 * n1;
  const r1 = i0Next * n1;

  const c00 = values[r0 + i1]!;
  const c01 = values[r0 + i1Next]!;
  const c10 = values[r1 + i1]!;
  const c11 = values[r1 + i1Next]!;

  const c0 = c00 + (c01 - c00) * t1;
  const c1 = c10 + (c11 - c10) * t1;
  return c0 + (c1 - c0) * t0;
}

/** 3D 查表（行主序：idx = (i0 * n1 + i1) * n2 + i2） */
export function interp3D(
  grid0: Float64Array,
  grid1: Float64Array,
  grid2: Float64Array,
  values: Float64Array,
  x0: number,
  x1: number,
  x2: number,
  cursor?: HuntCursor,
  cursorOffset = 0
): number {
  const n1 = grid1.length;
  const n2 = grid2.length;

  const i0 = huntIndex(grid0, x0, cursor ? cursor.indices[cursorOffset]! : 0);
  const i1 = huntIndex(grid1, x1, cursor ? cursor.indices[cursorOffset + 1]! : 0);
  const i2 = huntIndex(grid2, x2, cursor ? cursor.indices[cursorOffset + 2]! : 0);
  if (cursor) {
    cursor.indices[cursorOffset] = i0;
    cursor.indices[cursorOffset + 1] = i1;
    cursor.indices[cursorOffset + 2] = i2;
  }

  const t0 = axisFrac(grid0, i0, x0);
  const t1 = axisFrac(grid1, i1, x1);
  const t2 = axisFrac(grid2, i2, x2);

  const i0Next = grid0.length > 1 ? i0 + 1 : i0;
  const i1Next = n1 > 1 ? i1 + 1 : i1;
  const i2Next = n2 > 1 ? i2 + 1 : i2;

  const b00 = (i0 * n1 + i1) * n2;
  const b01 = (i0 * n1 + i1Next) * n2;
  const b10 = (i0Next * n1 + i1) * n2;
  const b11 = (i0Next * n1 + i1Next) * n2;

  const c00 = values[b00 + i2]! + (values[b00 + i2Next]! - values[b00 + i2]!) * t2;
  const c01 = values[b01 + i2]! + (values[b01 + i2Next]! - values[b01 + i2]!) * t2;
  const c10 = values[b10 + i2]! + (values[b10 + i2Next]! - values[b10 + i2]!) * t2;
  const c11 = values[b11 + i2]! + (values[b11 + i2Next]! - values[b11 + i2]!) * t2;

  const c0 = c00 + (c01 - c00) * t1;
  const c1 = c10 + (c11 - c10) * t1;
  return c0 + (c1 - c0) * t0;
}

/** 4D 查表（行主序：idx = ((i0 * n1 + i1) * n2 + i2) * n3 + i3） */
export function interp4D(
  grid0: Float64Array,
  grid1: Float64Array,
  grid2: Float64Array,
  grid3: Float64Array,
  values: Float64Array,
  x0: number,
  x1: number,
  x2: number,
  x3: number,
  cursor?: HuntCursor,
  cursorOffset = 0
): number {
  const n1 = grid1.length;
  const n2 = grid2.length;
  const n3 = grid3.length;

  const i0 = huntIndex(grid0, x0, cursor ? cursor.indices[cursorOffset]! : 0);
  const i1 = huntIndex(grid1, x1, cursor ? cursor.indices[cursorOffset + 1]! : 0);
  const i2 = huntIndex(grid2, x2, cursor ? cursor.indices[cursorOffset + 2]! : 0);
  const i3 = huntIndex(grid3, x3, cursor ? cursor.indices[cursorOffset + 3]! : 0);
  if (cursor) {
    cursor.indices[cursorOffset] = i0;
    cursor.indices[cursorOffset + 1] = i1;
    cursor.indices[cursorOffset + 2] = i2;
    cursor.indices[cursorOffset + 3] = i3;
  }

  const t0 = axisFrac(grid0, i0, x0);
  const t1 = axisFrac(grid1, i1, x1);
  const t2 = axisFrac(grid2, i2, x2);
  const t3 = axisFrac(grid3, i3, x3);

  const i0Next = grid0.length > 1 ? i0 + 1 : i0;
  const i1Next = n1 > 1 ? i1 + 1 : i1;
  const i2Next = n2 > 1 ? i2 + 1 : i2;
  const i3Next = n3 > 1 ? i3 + 1 : i3;

  const stride0 = n1 * n2 * n3;
  const stride1 = n2 * n3;
  const stride2 = n3;

  const interpSlice = (idx0: number): number => {
    const o0 = idx0 * stride0;
    const o00 = o0 + i1 * stride1 + i2 * stride2;
    const o01 = o0 + i1 * stride1 + i2Next * stride2;
    const o10 = o0 + i1Next * stride1 + i2 * stride2;
    const o11 = o0 + i1Next * stride1 + i2Next * stride2;

    const d00 = values[o00 + i3]! + (values[o00 + i3Next]! - values[o00 + i3]!) * t3;
    const d01 = values[o01 + i3]! + (values[o01 + i3Next]! - values[o01 + i3]!) * t3;
    const d10 = values[o10 + i3]! + (values[o10 + i3Next]! - values[o10 + i3]!) * t3;
    const d11 = values[o11 + i3]! + (values[o11 + i3Next]! - values[o11 + i3]!) * t3;

    const d0 = d00 + (d01 - d00) * t2;
    const d1 = d10 + (d11 - d10) * t2;
    return d0 + (d1 - d0) * t1;
  };

  const s0 = interpSlice(i0);
  const s1 = interpSlice(i0Next);
  return s0 + (s1 - s0) * t0;
}

/**
 * 三次 Hermite 平滑阶跃函数：u <= 0 返回 0，u >= 1 返回 1，中间为 3u^2 - 2u^3。
 */
export function smoothstep01(u: number): number {
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  return u * u * (3 - 2 * u);
}

/**
 * 内侧过渡带权重函数（用于气动凸组合硬红线）：
 * - 表核心区 [min + width, max - width] 内恒返回 1；
 * - 内侧过渡带 [min, min + width] 与 [max - width, max] 内按 Hermite 平滑降至 0；
 * - 表外 x <= min 或 x >= max 严格返回 0（杜绝表外外推）。
 */
export function interiorBlendWeight(x: number, min: number, max: number, width: number): number {
  if (x <= min || x >= max) return 0;
  if (width <= 0) return 1;
  const effWidth = Math.min(width, 0.5 * (max - min));
  if (x < min + effWidth) {
    return smoothstep01((x - min) / effWidth);
  }
  if (x > max - effWidth) {
    return smoothstep01((max - x) / effWidth);
  }
  return 1;
}
