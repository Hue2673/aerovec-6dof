import {
  BackSide,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  DoubleSide,
  LessEqualDepth,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  ShaderMaterial,
  SphereGeometry,
  Texture,
  Vector2,
  Vector3
} from 'three';
import { ACES_TONEMAP_GLSL } from './airframeBuilder.js';

export type LightingPresetId = 'day' | 'golden_hour' | 'dusk';

export interface LightingPresetConfig {
  readonly id: LightingPresetId;
  readonly labelZh: string;
  readonly shortLabelZh: string;
  readonly sunDir: Vector3;
  readonly sunColor: Color;
  readonly ambientSky: Color;
  readonly ambientGround: Color;
  readonly lowZenith: Color;
  readonly highZenith: Color;
  readonly lowMid: Color;
  readonly highMid: Color;
  readonly lowHorizon: Color;
  readonly highHorizon: Color;
  readonly lowFog: Color;
  readonly highFog: Color;
  readonly fogDensityBase: number;
  readonly lightEmissiveBoost: number;
  readonly waterDeep: Color;
  readonly waterShallow: Color;
  readonly cloudTop: Color;
  readonly cloudBottom: Color;
  readonly cirrusTint: Color;
}

export const LIGHTING_PRESET_ORDER: readonly LightingPresetId[] = ['day', 'golden_hour', 'dusk'];

export const LIGHTING_PRESETS: Readonly<Record<LightingPresetId, LightingPresetConfig>> = {
  day: {
    id: 'day',
    labelZh: '晴昼',
    shortLabelZh: '晴昼',
    sunDir: new Vector3(0.54, 0.62, -0.57).normalize(),
    sunColor: new Color(0xfff4e0),
    ambientSky: new Color(0x76b4ec),
    ambientGround: new Color(0x3a4a46),
    lowZenith: new Color(0x0b2c68),
    highZenith: new Color(0x030c20),
    lowMid: new Color(0x2d70be),
    highMid: new Color(0x0f356b),
    lowHorizon: new Color(0x9dc6e4),
    highHorizon: new Color(0x4d7fb2),
    lowFog: new Color(0x95c0df),
    highFog: new Color(0x3d6d9e),
    fogDensityBase: 0.000018,
    lightEmissiveBoost: 0.25,
    waterDeep: new Color(0x092b48),
    waterShallow: new Color(0x166478),
    cloudTop: new Color(0xf8fbff),
    cloudBottom: new Color(0x88a2bd),
    cirrusTint: new Color(0xe4effa)
  },
  golden_hour: {
    id: 'golden_hour',
    labelZh: '黄金黄昏',
    shortLabelZh: '黄昏',
    sunDir: new Vector3(0.52, 0.19, -0.83).normalize(),
    sunColor: new Color(0xffb566),
    ambientSky: new Color(0x5b6fa6),
    ambientGround: new Color(0x3f342d),
    lowZenith: new Color(0x132452),
    highZenith: new Color(0x050b1c),
    lowMid: new Color(0x465c8c),
    highMid: new Color(0x182b52),
    lowHorizon: new Color(0xe8a169),
    highHorizon: new Color(0x7e5f68),
    lowFog: new Color(0xd89c70),
    highFog: new Color(0x5b4c5e),
    fogDensityBase: 0.000021,
    lightEmissiveBoost: 0.95,
    waterDeep: new Color(0x0c2138),
    waterShallow: new Color(0x1f4f61),
    cloudTop: new Color(0xffd7a8),
    cloudBottom: new Color(0x5b5b78),
    cirrusTint: new Color(0xffcfa0)
  },
  dusk: {
    id: 'dusk',
    labelZh: '暮色微光',
    shortLabelZh: '暮色',
    sunDir: new Vector3(0.64, 0.08, -0.76).normalize(),
    sunColor: new Color(0xdc8868),
    ambientSky: new Color(0x334d82),
    ambientGround: new Color(0x1b2334),
    lowZenith: new Color(0x060e24),
    highZenith: new Color(0x020510),
    lowMid: new Color(0x162952),
    highMid: new Color(0x08132e),
    lowHorizon: new Color(0x6b566e),
    highHorizon: new Color(0x2e3452),
    lowFog: new Color(0x414664),
    highFog: new Color(0x1f2842),
    fogDensityBase: 0.000022,
    lightEmissiveBoost: 1.65,
    waterDeep: new Color(0x051124),
    waterShallow: new Color(0x0f2d46),
    cloudTop: new Color(0x8c7e98),
    cloudBottom: new Color(0x202b46),
    cirrusTint: new Color(0xb5868a)
  }
};

// 世界核心锚点常量（Three.js Y-up 坐标：+X 东, -Z 北, +Y 上）
export const SEA_SURFACE_Y = -0.25;
export const CARRIER_WORLD_X = 3200;
export const CARRIER_WORLD_Z = -6800;
export const ESCORT_1_WORLD_X = 2450;
export const ESCORT_1_WORLD_Z = -6000;
export const ESCORT_2_WORLD_X = 4050;
export const ESCORT_2_WORLD_Z = -7600;
export const BRIDGE_WEST_X = 1660;
export const BRIDGE_EAST_X = 3460;
export const BRIDGE_WORLD_Z = -3800;
export const SUMMIT_RADAR_X = -3350;
export const SUMMIT_RADAR_Z = -4900;

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * 确定性海岸线 X 坐标（TS 与 GLSL 严格同源）：
 * 始终 >= 1500m，严格位于机场盆地东边界 (+1190m) 之外，确保跑道与基地零进水、零穿插。
 */
export function sampleCoastlineX(wz: number): number {
  return 1860.0 + 240.0 * Math.sin(wz * 0.00024) + 120.0 * Math.cos(wz * 0.00053);
}

/**
 * 确定性峡谷中心线 X 坐标（TS 与 GLSL 严格同源）：
 * 从机场西北方切入连绵北山，形成可低空高速穿越的险峻峡谷走廊与谷底河道。
 */
export function sampleCanyonCenterX(wz: number): number {
  const northDist = Math.max(0.0, -wz - 3800.0);
  return -1650.0 - 0.14 * northDist + 680.0 * Math.sin(wz * 0.00042);
}

/**
 * 纯函数、确定性、TS 与 GLSL 严格同源的 3D 视觉地形高程场（单位：米）：
 * - 机场盆地（x ∈ [-1110, +1190], z ∈ [-3750, +950]）：严格压平为 0.00m，保证物理接地与建筑零浮空/埋地；
 * - 东侧海域（x > sampleCoastlineX(z)）：平滑沉入海平面以下至 -95m，并保留桥东礁岩半岛；
 * - 环绕盆地北/西/南山脉：多倍频 Ridged Multifractal 塑造 900~2400m 岩壁与雪峰；
 * - 预设低空峡谷走廊：沿 sampleCanyonCenterX(z) 雕刻出陡峭谷壁与谷底河道。
 */
export function sampleVisualTerrainHeight(wx: number, wz: number): number {
  // 1. 机场盆地严格压平遮罩
  const dxBasin = Math.max(Math.abs(wx - 40.0) - 1150.0, 0.0);
  const dzBasin = Math.max(Math.abs(wz + 1400.0) - 2350.0, 0.0);
  const dBasin = Math.hypot(dxBasin, dzBasin);
  const basinMask = smoothstepJS(0.0, 1950.0, dBasin);

  // 2. 东侧海域海岸线与跨湾大桥东端礁岩半岛
  const coastX = sampleCoastlineX(wz);
  const seaBlend = smoothstepJS(coastX - 180.0, coastX + 680.0, wx);
  const seabedDrop = smoothstepJS(coastX + 20.0, coastX + 1250.0, wx);

  const islandDist = Math.hypot((wx - 3560.0) * 0.85, (wz + 3800.0) * 1.1);
  const islandMask = 1.0 - smoothstepJS(240.0, 620.0, islandDist);

  // 盆地内部严格返回 0.00m（无山包、无海底下沉）
  if (basinMask <= 0.0 && seabedDrop <= 0.0 && islandMask <= 0.0) {
    return 0.0;
  }

  // 3. 多倍频旋转山脊噪声（Ridged Multifractal，零 PRNG 位宽差异）
  const p0 = 1.0 - Math.abs(Math.sin(wx * 0.000175 + wz * 0.000125 + 0.6));
  const p1 = 1.0 - Math.abs(Math.sin(-wx * 0.000235 + wz * 0.000285 + 1.9));
  const p2 = 1.0 - Math.abs(Math.sin(wx * 0.00049 - wz * 0.00037 + 0.3));
  const p3 = 1.0 - Math.abs(Math.sin(wx * 0.00086 + wz * 0.00074 + 2.4));
  const p4 = 1.0 - Math.abs(Math.sin(-wx * 0.00155 + wz * 0.00128 + 1.1));

  const ridgeMacro = p0 * p0 * 0.56 + p1 * p1 * 0.44;
  const ridgeDetail = p2 * p2 * 0.52 + p3 * p3 * 0.30 + p4 * p4 * 0.18;
  const combinedRidge = ridgeMacro * 0.64 + ridgeDetail * 0.36;

  // 方位宏观山系抬升：北山主脉（1200~2350m）+ 西山高脊（1000~2150m）+ 南山丘陵（700~1400m）
  const northMassif = smoothstepJS(-3900.0, -9800.0, wz) * (1.0 - smoothstepJS(600.0, 2200.0, wx));
  const westMassif = smoothstepJS(-1450.0, -5600.0, wx);
  const southMassif = smoothstepJS(1200.0, 7500.0, wz) * (1.0 - smoothstepJS(600.0, 2200.0, wx));
  const massifBoost = 0.62 + 0.72 * northMassif + 0.54 * westMassif + 0.28 * southMassif;

  let h = (240.0 + combinedRidge * 1420.0) * massifBoost;

  // 独立醒目雪峰增强（从跑道起飞抬头即见雪山天际线）
  const peakA = Math.exp(-((wx + 950.0) * (wx + 950.0) + (wz + 10800.0) * (wz + 10800.0)) / 9500000.0);
  const peakB = Math.exp(-((wx + 4200.0) * (wx + 4200.0) + (wz + 8400.0) * (wz + 8400.0)) / 10500000.0);
  const peakC = Math.exp(-((wx + 4900.0) * (wx + 4900.0) + (wz + 2600.0) * (wz + 2600.0)) / 9000000.0);
  h += (peakA * 960.0 + peakB * 880.0 + peakC * 720.0) * (0.65 + 0.35 * p2);

  // 4. 低空峡谷走廊雕刻（险峻谷壁 + 谷底河道）
  const canyonX = sampleCanyonCenterX(wz);
  const canyonDist = Math.abs(wx - canyonX);
  const canyonActive = smoothstepJS(-3400.0, -5000.0, wz);
  const canyonCarve = (1.0 - smoothstepJS(210.0, 920.0, canyonDist)) * canyonActive;
  const canyonRimBoost =
    smoothstepJS(550.0, 1150.0, canyonDist) *
    (1.0 - smoothstepJS(1400.0, 2700.0, canyonDist)) *
    canyonActive;

  h += canyonRimBoost * 320.0;
  const canyonFloorH = 34.0 + 18.0 * p3;
  h = h * (1.0 - canyonCarve * 0.94) + canyonFloorH * (canyonCarve * 0.94);

  // 压平机场盆地 + 海岸平滑入海
  h *= basinMask * (1.0 - seaBlend);

  // 桥东端礁岩半岛（供跨湾大桥东塔稳固着陆）
  const islandH = islandMask * (54.0 + 28.0 * p2);
  const seaFloorH = -95.0 * seabedDrop * (1.0 - islandMask);

  return h + islandH + seaFloorH;
}

/**
 * 与 sampleVisualTerrainHeight 100% 数学同源的 GLSL 高程函数
 */
export const WORLD_TERRAIN_HEIGHT_GLSL = `
float sampleCoastlineX(float wz) {
  return 1860.0 + 240.0 * sin(wz * 0.00024) + 120.0 * cos(wz * 0.00053);
}

float sampleCanyonCenterX(float wz) {
  float northDist = max(0.0, -wz - 3800.0);
  return -1650.0 - 0.14 * northDist + 680.0 * sin(wz * 0.00042);
}

float sampleVisualTerrainHeight(float wx, float wz) {
  float dxBasin = max(abs(wx - 40.0) - 1150.0, 0.0);
  float dzBasin = max(abs(wz + 1400.0) - 2350.0, 0.0);
  float dBasin = length(vec2(dxBasin, dzBasin));
  float basinMask = smoothstep(0.0, 1950.0, dBasin);

  float coastX = sampleCoastlineX(wz);
  float seaBlend = smoothstep(coastX - 180.0, coastX + 680.0, wx);
  float seabedDrop = smoothstep(coastX + 20.0, coastX + 1250.0, wx);

  float islandDist = length(vec2((wx - 3560.0) * 0.85, (wz + 3800.0) * 1.1));
  float islandMask = 1.0 - smoothstep(240.0, 620.0, islandDist);

  if (basinMask <= 0.0 && seabedDrop <= 0.0 && islandMask <= 0.0) {
    return 0.0;
  }

  float p0 = 1.0 - abs(sin(wx * 0.000175 + wz * 0.000125 + 0.6));
  float p1 = 1.0 - abs(sin(-wx * 0.000235 + wz * 0.000285 + 1.9));
  float p2 = 1.0 - abs(sin(wx * 0.00049 - wz * 0.00037 + 0.3));
  float p3 = 1.0 - abs(sin(wx * 0.00086 + wz * 0.00074 + 2.4));
  float p4 = 1.0 - abs(sin(-wx * 0.00155 + wz * 0.00128 + 1.1));

  float ridgeMacro = p0 * p0 * 0.56 + p1 * p1 * 0.44;
  float ridgeDetail = p2 * p2 * 0.52 + p3 * p3 * 0.30 + p4 * p4 * 0.18;
  float combinedRidge = ridgeMacro * 0.64 + ridgeDetail * 0.36;

  float northMassif = smoothstep(-3900.0, -9800.0, wz) * (1.0 - smoothstep(600.0, 2200.0, wx));
  float westMassif = smoothstep(-1450.0, -5600.0, wx);
  float southMassif = smoothstep(1200.0, 7500.0, wz) * (1.0 - smoothstep(600.0, 2200.0, wx));
  float massifBoost = 0.62 + 0.72 * northMassif + 0.54 * westMassif + 0.28 * southMassif;

  float h = (240.0 + combinedRidge * 1420.0) * massifBoost;

  float dxA = wx + 950.0; float dzA = wz + 10800.0;
  float peakA = exp(-(dxA * dxA + dzA * dzA) / 9500000.0);
  float dxB = wx + 4200.0; float dzB = wz + 8400.0;
  float peakB = exp(-(dxB * dxB + dzB * dzB) / 10500000.0);
  float dxC = wx + 4900.0; float dzC = wz + 2600.0;
  float peakC = exp(-(dxC * dxC + dzC * dzC) / 9000000.0);
  h += (peakA * 960.0 + peakB * 880.0 + peakC * 720.0) * (0.65 + 0.35 * p2);

  float canyonX = sampleCanyonCenterX(wz);
  float canyonDist = abs(wx - canyonX);
  float canyonActive = smoothstep(-3400.0, -5000.0, wz);
  float canyonCarve = (1.0 - smoothstep(210.0, 920.0, canyonDist)) * canyonActive;
  float canyonRimBoost =
    smoothstep(550.0, 1150.0, canyonDist) *
    (1.0 - smoothstep(1400.0, 2700.0, canyonDist)) *
    canyonActive;

  h += canyonRimBoost * 320.0;
  float canyonFloorH = 34.0 + 18.0 * p3;
  h = mix(h, canyonFloorH, canyonCarve * 0.94);

  h *= basinMask * (1.0 - seaBlend);

  float islandH = islandMask * (54.0 + 28.0 * p2);
  float seaFloorH = -95.0 * seabedDrop * (1.0 - islandMask);

  return h + islandH + seaFloorH;
}
`;

export interface SkyDomeRig {
  readonly mesh: Mesh;
  readonly uniforms: {
    uZenithColor: { value: Color };
    uMidColor: { value: Color };
    uHorizonColor: { value: Color };
    uGroundColor: { value: Color };
    uSunDir: { value: Vector3 };
    uSunColor: { value: Color };
    uCirrusTint: { value: Color };
    uTime: { value: number };
  };
}

export interface WorldTerrainUniforms {
  uMap: { value: Texture | null };
  uHasMap: { value: number };
  uHorizonColor: { value: Color };
  uSunDir: { value: Vector3 };
  uSunColor: { value: Color };
  uAmbientSky: { value: Color };
  uAmbientGround: { value: Color };
  uFogDensity: { value: number };
  uGridOpacity: { value: number };
  uSnapWorldXZ: { value: Vector2 };
  [uniform: string]: { value: unknown };
}

export interface WorldTerrainRig {
  readonly nearMesh: Mesh;
  readonly farMesh: Mesh;
  readonly nearUniforms: WorldTerrainUniforms;
  readonly farUniforms: WorldTerrainUniforms;
  readonly nearCellM: number;
  readonly farCellM: number;
}

export interface OceanRig {
  readonly mesh: Mesh;
  readonly uniforms: {
    uTime: { value: number };
    uSunDir: { value: Vector3 };
    uSunColor: { value: Color };
    uHorizonColor: { value: Color };
    uSkyColor: { value: Color };
    uWaterDeep: { value: Color };
    uWaterShallow: { value: Color };
    uFogDensity: { value: number };
    uWorldOffsetXZ: { value: Vector2 };
  };
}

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] | null {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  if (!ctx) return null;
  return [c, ctx];
}

/**
 * 512x512 高清战区地貌细节纹理（针叶林肌理、岩石裂纹、盆地农田/公路脉络、高频微颗粒）
 */
export function createTerrainDetailTexture(maxAnisotropy = 4): CanvasTexture | null {
  const size = 512;
  const pair = makeCanvas(size, size);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  ctx.fillStyle = '#5a665d';
  ctx.fillRect(0, 0, size, size);

  const palette = ['#48594e', '#5e6d57', '#6a7260', '#3f4f47', '#747a69', '#4f6055', '#7f8370', '#44544c'];
  let seed = 918273;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed;
  };

  for (let i = 0; i < 140; i++) {
    const r0 = nextRand();
    const x = r0 % size;
    const y = (r0 >>> 9) % size;
    const w = 24 + ((r0 >>> 18) % 84);
    const h = 22 + ((r0 >>> 23) % 80);
    ctx.fillStyle = palette[i % palette.length]!;
    ctx.globalAlpha = 0.65;
    ctx.fillRect(x, y, w, h);
    if (x + w > size) ctx.fillRect(x - size, y, w, h);
    if (y + h > size) ctx.fillRect(x, y - size, w, h);
    if (x + w > size && y + h > size) ctx.fillRect(x - size, y - size, w, h);
  }

  // 岩壁纹理与山脊斜坡明暗线
  ctx.globalAlpha = 0.34;
  for (let i = 0; i < 28; i++) {
    const r0 = nextRand();
    const x0 = r0 % size;
    const y0 = (r0 >>> 10) % size;
    const len = 70 + ((r0 >>> 19) % 130);
    ctx.strokeStyle = i % 2 === 0 ? '#232c28' : '#9aa18c';
    ctx.lineWidth = 3 + (i % 4) * 2;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x0 + len, y0 + ((i % 3) - 1) * 42);
    ctx.stroke();
  }

  // 高频精细颗粒肌理（提供低空高速飞掠锐利速度感）
  ctx.globalAlpha = 1;
  for (let i = 0; i < 4800; i++) {
    const r0 = nextRand();
    const x = r0 % size;
    const y = (r0 >>> 9) % size;
    ctx.fillStyle =
      i % 3 === 0
        ? 'rgba(18,24,20,0.26)'
        : i % 3 === 1
          ? 'rgba(216,226,204,0.18)'
          : 'rgba(32,46,38,0.20)';
    ctx.fillRect(x, y, 2, 2);
  }

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.magFilter = LinearFilter;
  tex.anisotropy = Math.min(4, Math.max(1, maxAnisotropy));
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * 构建零蠕动同心网格几何体（可选挖去中心矩形空洞用于远景山脉环，避免近远两层重叠过度绘制）
 */
function createSnappedTerrainGridGeo(
  segments: number,
  cellSizeM: number,
  innerHoleHalfCells = 0
): BufferGeometry {
  const half = segments / 2;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const gridStride = segments + 1;
  for (let iz = 0; iz <= segments; iz++) {
    const gz = (iz - half) * cellSizeM;
    for (let ix = 0; ix <= segments; ix++) {
      const gx = (ix - half) * cellSizeM;
      positions.push(gx, 0, gz);
      uvs.push(ix / segments, iz / segments);
    }
  }

  for (let iz = 0; iz < segments; iz++) {
    const cz = iz + 0.5 - half;
    for (let ix = 0; ix < segments; ix++) {
      const cx = ix + 0.5 - half;
      if (
        innerHoleHalfCells > 0 &&
        Math.abs(cx) < innerHoleHalfCells &&
        Math.abs(cz) < innerHoleHalfCells
      ) {
        continue;
      }
      const a = iz * gridStride + ix;
      const b = a + 1;
      const c = a + gridStride;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  geo.setIndex(indices);
  return geo;
}

function createTerrainShaderMaterial(
  uniforms: WorldTerrainUniforms,
  normalEpsM: number,
  isFarRing: boolean
): ShaderMaterial {
  return new ShaderMaterial({
    uniforms,
    vertexShader: `
      uniform vec3 uHorizonColor;
      uniform vec3 uSunDir;
      uniform float uFogDensity;
      uniform float uGridOpacity;
      uniform vec2 uSnapWorldXZ;
      varying vec2 vWorldXZ;
      varying vec3 vNormalW;
      varying float vHeightM;
      varying vec3 vHazeCol;
      varying float vFogMix;
      varying float vDetailFade;
      varying float vGridFade;
      varying float vGridLineW;
      varying float vRiverMask;
      ${WORLD_TERRAIN_HEIGHT_GLSL}

      void main() {
        vec2 wxz = position.xz + uSnapWorldXZ;
        float h = sampleVisualTerrainHeight(wxz.x, wxz.y);

        // 中心差分解析法线（拉足阳坡/阴坡明暗立体层次）
        float eps = ${normalEpsM.toFixed(1)};
        float hL = sampleVisualTerrainHeight(wxz.x - eps, wxz.y);
        float hR = sampleVisualTerrainHeight(wxz.x + eps, wxz.y);
        float hD = sampleVisualTerrainHeight(wxz.x, wxz.y - eps);
        float hU = sampleVisualTerrainHeight(wxz.x, wxz.y + eps);
        vNormalW = normalize(vec3(hL - hR, 2.0 * eps, hD - hU));

        // 峡谷谷底反光水脉权重
        float canyonX = sampleCanyonCenterX(wxz.y);
        float canyonDist = abs(wxz.x - canyonX);
        float canyonAct = smoothstep(-3600.0, -5200.0, wxz.y);
        vRiverMask = (1.0 - smoothstep(55.0, 145.0, canyonDist)) * canyonAct * (1.0 - smoothstep(58.0, 95.0, h));

        vec3 displaced = vec3(position.x, h${isFarRing ? ' - 3.5' : ''}, position.z);
        vec4 wp = modelMatrix * vec4(displaced, 1.0);
        vec3 toVert = wp.xyz - cameraPosition;
        float dist = length(toVert);
        vec3 viewDir = toVert / max(dist, 0.001);

        vWorldXZ = wxz;
        vHeightM = h;

        float sunAmt = max(dot(viewDir, uSunDir), 0.0);
        float s2 = sunAmt * sunAmt;
        vHazeCol = uHorizonColor + vec3(0.20, 0.14, 0.08) * (s2 * s2 * s2);

        float fd = uFogDensity * dist;
        float expFog = 1.0 - 1.0 / (1.0 + fd * (1.0 + 0.42 * fd));
        float horizonBlend = smoothstep(32000.0, 47000.0, dist);
        // 低谷薄雾增强纵深感（高海拔山峰更通透）
        float valleyMist = smoothstep(420.0, 20.0, h) * smoothstep(2500.0, 15000.0, dist) * 0.22;
        vFogMix = clamp(max(max(expFog, horizonBlend), valleyMist), 0.0, 1.0);

        vDetailFade = clamp(1.0 - smoothstep(2200.0, 15000.0, dist), 0.0, 1.0);
        vGridFade = clamp(1.0 - dist * 0.00009, 0.0, 1.0) * uGridOpacity * (1.0 - smoothstep(10.0, 90.0, abs(h)));
        vGridLineW = clamp(dist * 0.0011, 1.0, 5.2);

        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform float uHasMap;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientSky;
      uniform vec3 uAmbientGround;
      varying vec2 vWorldXZ;
      varying vec3 vNormalW;
      varying float vHeightM;
      varying vec3 vHazeCol;
      varying float vFogMix;
      varying float vDetailFade;
      varying float vGridFade;
      varying float vGridLineW;
      varying float vRiverMask;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 N = normalize(vNormalW);
        float slope = clamp(1.0 - N.y, 0.0, 1.0);

        // 双频地貌肌理采样（消除中低空灰浆感）
        vec3 detailTex = vec3(0.5);
        float microVar = 1.0;
        if (uHasMap > 0.5) {
          vec3 macroT = texture2D(uMap, vWorldXZ * 0.00038).rgb;
          vec3 fineT = texture2D(uMap, vWorldXZ * 0.0021).rgb;
          detailTex = mix(macroT, macroT * (0.64 + fineT * 1.12), 0.42 + 0.48 * vDetailFade);
          microVar = 0.72 + (detailTex.g * 0.62);
        }

        // 海拔 + 坡度分层生态着色：海岸沙滩 -> 盆地草甸 -> 深绿针叶林 -> 冷灰陡峭岩壁 -> 高山雪峰
        vec3 sandCol = vec3(0.54, 0.49, 0.39);
        vec3 basinCol = vec3(0.24, 0.34, 0.26);
        vec3 forestCol = vec3(0.14, 0.25, 0.19);
        vec3 alpineCol = vec3(0.28, 0.31, 0.27);
        vec3 rockCol = vec3(0.32, 0.35, 0.39);
        vec3 snowCol = vec3(0.86, 0.91, 0.96);

        float coastShore = smoothstep(-8.0, 14.0, vHeightM) * (1.0 - smoothstep(14.0, 48.0, vHeightM));
        vec3 baseAlbedo = mix(basinCol, forestCol, smoothstep(25.0, 260.0, vHeightM));
        baseAlbedo = mix(baseAlbedo, alpineCol, smoothstep(680.0, 1180.0, vHeightM));
        baseAlbedo = mix(baseAlbedo, sandCol, coastShore * 0.55);

        // 陡峭岩壁显露（坡度 > 0.16 或高海拔岩石带）
        float rockMask = clamp(smoothstep(0.14, 0.36, slope) + smoothstep(820.0, 1380.0, vHeightM) * 0.55, 0.0, 1.0);
        baseAlbedo = mix(baseAlbedo, rockCol * (0.85 + 0.32 * detailTex.r), rockMask);

        // 高山积雪山脊（海拔 > 1180m，陡崖自动滑落露岩）
        float snowLine = 1140.0 + sin(vWorldXZ.x * 0.0007 + vWorldXZ.y * 0.0005) * 110.0;
        float snowMask = smoothstep(snowLine, snowLine + 340.0, vHeightM) * (1.0 - smoothstep(0.38, 0.62, slope));
        baseAlbedo = mix(baseAlbedo * microVar, snowCol * (0.92 + 0.12 * detailTex.b), snowMask);

        // 谷底反光水脉
        vec3 riverCol = mix(vec3(0.06, 0.18, 0.28), uAmbientSky * 0.65, 0.35);
        baseAlbedo = mix(baseAlbedo, riverCol, vRiverMask);

        // 主日光漫反射 + 冷蓝背阴环境光（拉开阳坡/阴坡高对比立体反差）
        vec3 L = normalize(uSunDir);
        float ndl = max(dot(N, L), 0.0);
        float hemi = N.y * 0.5 + 0.5;
        vec3 ambient = mix(uAmbientGround, uAmbientSky, hemi) * (0.44 + 0.18 * snowMask);
        vec3 diffuse = uSunColor * (ndl * 1.18);
        vec3 col = baseAlbedo * (ambient + diffuse);

        // 谷底河道微弱太阳高光
        if (vRiverMask > 0.05) {
          col += uSunColor * vRiverMask * (0.12 + 0.24 * ndl);
        }

        // 盆地机场区域极淡战术经纬网（仅平地显示）
        if (vGridFade > 0.015) {
          vec2 g = abs(fract(vWorldXZ * 0.002 - 0.5) - 0.5) * 500.0;
          float lineMask = 1.0 - smoothstep(0.0, vGridLineW, min(g.x, g.y));
          col = mix(col, vec3(0.42, 0.58, 0.54), lineMask * vGridFade * 0.38);
        }

        col = mix(col, vHazeCol, vFogMix);
        col = acesToneMap(col * 1.04);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 双层同心零蠕动 3D 立体地形系统（2 DC）：
 * - 近中景高密网格（84×84，步长 260m，覆盖 21.8km × 21.8km）
 * - 远景山脉环（44×44 挖空中心，步长 2080m，覆盖 91.5km × 91.5km）
 * 每次平移严格按各自单元步长取整吸附，彻底消除高速飞行时的顶点蠕动（Zero Vertex Swimming）。
 */
export function createWorldTerrainRig(
  preset: LightingPresetConfig,
  gridOpacity: number,
  maxAnisotropy = 4
): WorldTerrainRig {
  const detailTex = createTerrainDetailTexture(maxAnisotropy);
  const nearCellM = 260;
  const farCellM = 2080;

  const makeUniforms = (): WorldTerrainUniforms => ({
    uMap: { value: detailTex },
    uHasMap: { value: detailTex ? 1.0 : 0.0 },
    uHorizonColor: { value: preset.lowHorizon.clone() },
    uSunDir: { value: preset.sunDir.clone() },
    uSunColor: { value: preset.sunColor.clone() },
    uAmbientSky: { value: preset.ambientSky.clone() },
    uAmbientGround: { value: preset.ambientGround.clone() },
    uFogDensity: { value: preset.fogDensityBase },
    uGridOpacity: { value: gridOpacity },
    uSnapWorldXZ: { value: new Vector2(0, 0) }
  });

  const nearUniforms = makeUniforms();
  const farUniforms = makeUniforms();

  const nearGeo = createSnappedTerrainGridGeo(84, nearCellM, 0);
  // 远景环挖空中心 ±4.5 格（±9360m），略微重叠近景边缘（±10920m）避免任何裂缝
  const farGeo = createSnappedTerrainGridGeo(44, farCellM, 4.5);

  const nearMesh = new Mesh(nearGeo, createTerrainShaderMaterial(nearUniforms, 36.0, false));
  nearMesh.frustumCulled = false;

  const farMesh = new Mesh(farGeo, createTerrainShaderMaterial(farUniforms, 180.0, true));
  farMesh.frustumCulled = false;

  return {
    nearMesh,
    farMesh,
    nearUniforms,
    farUniforms,
    nearCellM,
    farCellM
  };
}

/**
 * 1 DC 单 Pass 动态写实海面：
 * - 仅覆盖东侧海域（wx >= 1260m，与机场平地严格隔离零 Z-fighting）
 * - 双频解析动态波纹法线 + 太阳镜面波光带（Sun Glitter Path）+ 菲涅尔天空反射
 * - 浅海/深海色深渐变 + 海岸线动态白沫 + 航母与双护航舰解析 Kelvin V 形白沫尾迹（零额外 DC）
 */
export function createDynamicOceanRig(preset: LightingPresetConfig): OceanRig {
  const widthX = 48000;
  const depthZ = 82000;
  const geo = new PlaneGeometry(widthX, depthZ, 30, 34);
  geo.rotateX(-Math.PI / 2);
  // 将本地 X 平移到 [0, widthX]，这样 mesh.position.x = 1260 - originE 时，世界 X 严格从 1260m 起向东延展
  geo.translate(widthX * 0.5, 0, 0);

  const uniforms = {
    uTime: { value: 0 },
    uSunDir: { value: preset.sunDir.clone() },
    uSunColor: { value: preset.sunColor.clone() },
    uHorizonColor: { value: preset.lowHorizon.clone() },
    uSkyColor: { value: preset.lowMid.clone() },
    uWaterDeep: { value: preset.waterDeep.clone() },
    uWaterShallow: { value: preset.waterShallow.clone() },
    uFogDensity: { value: preset.fogDensityBase },
    uWorldOffsetXZ: { value: new Vector2(1260, 0) }
  };

  const mat = new ShaderMaterial({
    uniforms,
    side: DoubleSide,
    vertexShader: `
      uniform vec2 uWorldOffsetXZ;
      uniform float uFogDensity;
      uniform vec3 uHorizonColor;
      uniform vec3 uSunDir;
      varying vec2 vWorldXZ;
      varying vec3 vWorldPos;
      varying vec3 vHazeCol;
      varying float vFogMix;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldXZ = position.xz + uWorldOffsetXZ;

        vec3 toVert = wp.xyz - cameraPosition;
        float dist = length(toVert);
        vec3 viewDir = toVert / max(dist, 0.001);
        float sunAmt = max(dot(viewDir, uSunDir), 0.0);
        float s2 = sunAmt * sunAmt;
        vHazeCol = uHorizonColor + vec3(0.22, 0.14, 0.08) * (s2 * s2 * s2);

        float fd = uFogDensity * dist;
        float expFog = 1.0 - 1.0 / (1.0 + fd * (1.0 + 0.42 * fd));
        float horizonBlend = smoothstep(30000.0, 45000.0, dist);
        vFogMix = clamp(max(expFog, horizonBlend), 0.0, 1.0);

        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uSkyColor;
      uniform vec3 uWaterDeep;
      uniform vec3 uWaterShallow;
      varying vec2 vWorldXZ;
      varying vec3 vWorldPos;
      varying vec3 vHazeCol;
      varying float vFogMix;
      ${ACES_TONEMAP_GLSL}

      float kelvinWake(vec2 wxz, vec2 shipPos, float wakeLen, float halfBeam, float t) {
        // 舰船向北 (-Z) 航行，尾迹在 +Z 后方展开
        float dz = wxz.y - shipPos.y;
        if (dz < 18.0 || dz > wakeLen) return 0.0;
        float dx = abs(wxz.x - shipPos.x);
        float progress = (dz - 18.0) / wakeLen;
        float armX = halfBeam + dz * 0.21;
        float armBand = exp(-pow((dx - armX) / (10.0 + progress * 24.0), 2.0));
        float centerWash = exp(-pow(dx / (halfBeam * 0.65 + progress * 10.0), 2.0)) * 0.72;
        float ripple = 0.76 + 0.24 * sin(dz * 0.18 - t * 4.2 + dx * 0.08);
        float fade = (1.0 - progress) * (1.0 - progress) * smoothstep(18.0, 65.0, dz);
        return clamp((armBand * 0.92 + centerWash) * fade * ripple, 0.0, 1.0);
      }

      void main() {
        float coastX = 1860.0 + 240.0 * sin(vWorldXZ.y * 0.00024) + 120.0 * cos(vWorldXZ.y * 0.00053);
        float shoreDist = vWorldXZ.x - coastX;
        // 陆地内侧裁剪，彻底杜绝任何海岸穿插闪烁
        if (shoreDist < -60.0) discard;

        // 礁岩半岛周围也计算浅滩白沫
        float islDist = length(vec2((vWorldXZ.x - 3560.0) * 0.85, (vWorldXZ.y + 3800.0) * 1.1));
        float shallowMask = clamp(1.0 - smoothstep(-10.0, 950.0, shoreDist), 0.0, 1.0);
        shallowMask = max(shallowMask, 1.0 - smoothstep(420.0, 900.0, islDist));

        // 双频解析动态海浪法线
        float t = uTime;
        vec2 p = vWorldXZ;
        float w1 = sin(p.x * 0.017 + p.y * 0.011 + t * 1.45) + cos(p.x * 0.011 - p.y * 0.019 + t * 1.15);
        float w2 = sin(p.x * 0.052 - p.y * 0.044 - t * 2.35) * 0.5 + cos(p.x * 0.038 + p.y * 0.061 + t * 1.9);
        float w3 = sin(p.x * 0.11 + p.y * 0.095 + t * 3.1) * 0.28;
        vec3 N = normalize(vec3((w1 * 0.034 + w2 * 0.046 + w3 * 0.028), 1.0, (w1 * 0.028 - w2 * 0.042 + w3 * 0.024)));

        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uSunDir);

        // 菲涅尔天空反射（高掠射角呈现镜面海天一体感）
        float ndv = max(dot(N, V), 0.0);
        float f1 = 1.0 - ndv;
        float fresnel = clamp(0.04 + 0.92 * (f1 * f1 * f1 * f1), 0.0, 0.96);

        vec3 R = reflect(-V, N);
        vec3 skyRefl = mix(uHorizonColor, uSkyColor, smoothstep(0.0, 0.55, max(R.y, 0.0)));

        // 深浅海水体色深渐变
        vec3 waterBody = mix(uWaterDeep, uWaterShallow, shallowMask * 0.78);
        vec3 col = mix(waterBody, skyRefl, fresnel * 0.84);

        // 太阳波光高光带（Sun Glitter Path）
        vec3 H = normalize(L + V);
        float ndh = max(dot(N, H), 0.0);
        float h4 = ndh * ndh * ndh * ndh;
        float h16 = h4 * h4 * h4 * h4;
        float h64 = h16 * h16 * h16 * h16;
        float h256 = h64 * h64 * h64 * h64;
        vec3 glitter = uSunColor * (h256 * 3.8 + h64 * 0.75 + h16 * 0.10);
        col += glitter;

        // 海岸线与岛礁碎浪白沫
        float shoreWave = 0.55 + 0.45 * sin(shoreDist * 0.08 - t * 2.2 + p.y * 0.015);
        float foamShore = (1.0 - smoothstep(0.0, 125.0, abs(shoreDist - 35.0))) * shoreWave * 0.55;
        float foamIsl = (1.0 - smoothstep(380.0, 560.0, islDist)) * shoreWave * 0.5;

        // 航母 + 双护航舰解析 Kelvin V 形尾迹（零额外 DC）
        float wakeC = kelvinWake(vWorldXZ, vec2(${CARRIER_WORLD_X.toFixed(1)}, ${CARRIER_WORLD_Z.toFixed(1)}), 1650.0, 34.0, t);
        float wakeE1 = kelvinWake(vWorldXZ, vec2(${ESCORT_1_WORLD_X.toFixed(1)}, ${ESCORT_1_WORLD_Z.toFixed(1)}), 880.0, 12.0, t);
        float wakeE2 = kelvinWake(vWorldXZ, vec2(${ESCORT_2_WORLD_X.toFixed(1)}, ${ESCORT_2_WORLD_Z.toFixed(1)}), 880.0, 12.0, t);
        float totalFoam = clamp(foamShore + foamIsl + wakeC * 0.92 + (wakeE1 + wakeE2) * 0.78, 0.0, 0.92);

        vec3 foamCol = mix(vec3(0.76, 0.84, 0.90), uSunColor * 0.95 + vec3(0.18), 0.35);
        col = mix(col, foamCol, totalFoam);

        col = mix(col, vHazeCol, vFogMix);
        col = acesToneMap(col * 1.05);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });

  const mesh = new Mesh(geo, mat);
  mesh.frustumCulled = false;
  return { mesh, uniforms };
}

/**
 * Early-Z 后置瑞利 + Mie + 高空稀薄卷云层天空穹顶（1 DC，响应三档实时光照）
 */
export function createDynamicSkyDome(preset: LightingPresetConfig): SkyDomeRig {
  const uniforms = {
    uZenithColor: { value: preset.lowZenith.clone() },
    uMidColor: { value: preset.lowMid.clone() },
    uHorizonColor: { value: preset.lowHorizon.clone() },
    uGroundColor: { value: preset.ambientGround.clone() },
    uSunDir: { value: preset.sunDir.clone() },
    uSunColor: { value: preset.sunColor.clone() },
    uCirrusTint: { value: preset.cirrusTint.clone() },
    uTime: { value: 0 }
  };

  const mat = new ShaderMaterial({
    side: BackSide,
    depthTest: true,
    depthWrite: false,
    depthFunc: LessEqualDepth,
    fog: false,
    uniforms,
    vertexShader: `
      uniform vec3 uZenithColor;
      uniform vec3 uMidColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uGroundColor;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      varying vec3 vSkyBase;
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(position);
        vDir = d;
        float h = d.y;
        vec3 col;
        if (h >= 0.0) {
          float lowMix = pow(clamp(h * 2.8, 0.0, 1.0), 0.52);
          float highMix = pow(clamp((h - 0.10) / 0.90, 0.0, 1.0), 0.72);
          col = mix(uHorizonColor, uMidColor, lowMix);
          col = mix(col, uZenithColor, highMix);
          float sunDot = max(dot(d, uSunDir), 0.0);
          float s2 = sunDot * sunDot;
          float horizonBand = 1.0 / (1.0 + h * 9.0);
          col += uSunColor * 0.28 * (s2 * s2 * sunDot) * (0.32 + 0.68 * horizonBand);
        } else {
          float gMix = pow(clamp(-h * 5.2, 0.0, 1.0), 0.65);
          col = mix(uHorizonColor, uGroundColor, gMix);
        }
        vSkyBase = col;
        vec4 clip = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_Position = clip.xyww;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uCirrusTint;
      uniform float uTime;
      varying vec3 vSkyBase;
      varying vec3 vDir;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 d = normalize(vDir);
        vec3 col = vSkyBase;
        if (d.y > -0.02) {
          float sunDot = max(dot(d, uSunDir), 0.0);
          float s2 = sunDot * sunDot;
          float s4 = s2 * s2;
          float s16 = s4 * s4 * s4 * s4;
          col += uSunColor * s16 * 0.42;
          float sunDisc = smoothstep(0.9980, 0.9993, sunDot);
          col += uSunColor * sunDisc * 1.75;

          // 高空稀薄卷云层（纯程序化零额外 DC，拉满天穹纵深）
          if (d.y > 0.04) {
            vec2 skyUv = d.xz / (d.y + 0.18);
            float drift = uTime * 0.0025;
            float wA = sin(skyUv.x * 2.1 + skyUv.y * 0.85 + drift) * cos(skyUv.y * 1.65 - skyUv.x * 0.55);
            float wB = sin(skyUv.x * 4.8 - skyUv.y * 2.3 + wA * 1.4 - drift * 1.6);
            float cirrus = smoothstep(0.32, 0.86, 0.5 + 0.34 * wA + 0.24 * wB);
            float altFade = smoothstep(0.04, 0.20, d.y) * (1.0 - smoothstep(0.68, 0.96, d.y));
            vec3 cirrusCol = mix(uCirrusTint, uSunColor * 1.15, s2 * 0.45);
            col = mix(col, cirrusCol, cirrus * altFade * 0.34);
          }
        }
        col = acesToneMap(col * 1.05);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });

  const mesh = new Mesh(new SphereGeometry(1000, 24, 14), mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 100;
  return { mesh, uniforms };
}
