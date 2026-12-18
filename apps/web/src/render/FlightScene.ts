import {
  BackSide,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  ClampToEdgeWrapping,
  Color,
  CylinderGeometry,
  DoubleSide,
  DynamicDrawUsage,
  FogExp2,
  Group,
  InstancedMesh,
  LessEqualDepth,
  Line,
  LineBasicMaterial,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  NoToneMapping,
  OctahedronGeometry,
  PerspectiveCamera,
  PlaneGeometry,
  Quaternion,
  RepeatWrapping,
  RingGeometry,
  SRGBColorSpace,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  Texture,
  Vector3,
  WebGLRenderer,
  type Material,
  type Object3D
} from 'three';
import type { AirframeKind, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';
import type { TacticalTargetScreen } from '../tactical/MissionDirector.js';
import {
  ACES_TONEMAP_GLSL,
  createAfterburnerPlumeMaterial,
  createAirframePanelTexture,
  createFighterRig,
  createMergedMissileGeometry,
  createMilitaryAirframeMaterial,
  mergeStaticGeometries,
  type AfterburnerPlumeUniforms,
  type FighterRig,
  type StaticGeoPart
} from './airframeBuilder.js';
import {
  MAX_TELEMETRY_TARGETS,
  MAX_TELEMETRY_VEHICLES,
  T_OFF_ACTIVE,
  T_OFF_POS_D,
  T_OFF_POS_E,
  T_OFF_POS_N,
  TARGET_BLOCK_STRIDE,
  TF_F_AB_MASK,
  TF_F_ALPHA,
  TF_F_DELTA_A,
  TF_F_DELTA_E,
  TF_F_DELTA_R,
  TF_F_GEAR_DEPLOYED,
  TF_F_NOZZLE_0,
  TF_F_NOZZLE_1,
  TF_F_NOZZLE_2,
  TF_F_NOZZLE_3,
  TF_F_NOZZLE_COUNT,
  TF_F_NZ,
  TF_F_POS_D,
  TF_F_POS_E,
  TF_F_POS_N,
  TF_F_Q0,
  TF_F_Q1,
  TF_F_Q2,
  TF_F_Q3,
  TF_F_SPOOL,
  TF_F_THROTTLE,
  TF_F_VEL_D,
  TF_F_VEL_E,
  TF_F_VEL_N,
  TF_PAUSED,
  TF_SEQ,
  TF_TARGET_COUNT,
  TF_TARGETS_OFFSET,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_BURNING,
  V_FLAG_MOUNTED,
  V_OFF_FLAGS,
  V_OFF_POS_D,
  V_OFF_POS_E,
  V_OFF_POS_N,
  V_OFF_Q0,
  V_OFF_Q1,
  V_OFF_Q2,
  V_OFF_Q3,
  VEHICLE_BLOCK_STRIDE
} from '../worker/simProtocol.js';

export type CameraMode = 'chase' | 'cockpit' | 'orbit' | 'missile';
export type RenderQualityTier = 'standard' | 'eco';

export interface RenderQualityProfile {
  readonly tier: RenderQualityTier;
  readonly maxPixelRatio: number;
  readonly antialias: boolean;
  readonly anisotropy: number;
  readonly cloudCount: number;
  readonly enableWingtipTrails: boolean;
  readonly terrainGridOpacity: number;
}

export interface SceneRenderInfo {
  readonly calls: number;
  readonly triangles: number;
  readonly geometries: number;
  readonly textures: number;
  readonly drsScale: number;
  readonly gpuMs: number | null;
  readonly antialias: boolean;
  readonly anisotropy: number;
}

/**
 * 画质清晰度预算分层：
 * - standard（默认高清档）：移动端与桌面端均放开至原生视网膜上限 2.5x DPR + 硬件原生 MSAA + 4x 各向异性过滤，
 *   彻底对齐 DOM 字体与 3D 战机清晰度，把手机 TBDR GPU 富余算力精准换成肉眼锐度；
 * - eco（省电档）：保留 1.0x 低倍率与轻量预算供弱机切换。
 */
export function resolveQualityProfile(
  tier: RenderQualityTier,
  isMobile: boolean
): RenderQualityProfile {
  if (tier === 'eco') {
    return {
      tier: 'eco',
      maxPixelRatio: 1.0,
      antialias: false,
      anisotropy: 2,
      cloudCount: 4,
      enableWingtipTrails: false,
      terrainGridOpacity: 0.12
    };
  }
  if (isMobile) {
    return {
      tier: 'standard',
      maxPixelRatio: 2.5,
      antialias: true,
      anisotropy: 4,
      cloudCount: 8,
      enableWingtipTrails: true,
      terrainGridOpacity: 0.14
    };
  }
  return {
    tier: 'standard',
    maxPixelRatio: 2.5,
    antialias: true,
    anisotropy: 4,
    cloudCount: 12,
    enableWingtipTrails: true,
    terrainGridOpacity: 0.15
  };
}

/**
 * 动态分辨率缩放（DRS）纯计算器（清晰度优先策略）：
 * - 60 FPS 满帧（<= 21ms，即 >= 48 FPS）严禁主动降分辨率，并快速恢复至 1.0；
 * - 仅在真实帧率持续掉出 48 FPS 以下（> 21ms）时才温和介入，且默认下限不低于 0.72。
 */
export function computeAdaptiveRenderScale(
  currentScale: number,
  frameIntervalEmaMs: number,
  minScale = 0.72,
  maxScale = 1.0
): number {
  if (!Number.isFinite(frameIntervalEmaMs) || frameIntervalEmaMs <= 0) {
    return currentScale;
  }
  if (frameIntervalEmaMs > 45) {
    return Math.max(minScale, Number((currentScale - 0.08).toFixed(2)));
  }
  if (frameIntervalEmaMs > 21) {
    return Math.max(minScale, Number((currentScale - 0.04).toFixed(2)));
  }
  if (frameIntervalEmaMs <= 18.5 && currentScale < maxScale) {
    return Math.min(maxScale, Number((currentScale + 0.06).toFixed(2)));
  }
  return currentScale;
}

/**
 * 座舱大迎角（>18°）与高过载（>5.5G）微幅气动抖振偏移纯计算（确定性高频低幅颤振，零堆分配）
 */
export function computeCockpitBuffetOffset(
  alphaDeg: number,
  nzG: number,
  simTimeSec: number,
  out: { x: number; y: number }
): { x: number; y: number } {
  const alphaExcess = Math.max(0, Math.abs(alphaDeg) - 18) / 28;
  const gExcess = Math.max(0, Math.abs(nzG) - 5.5) / 4.5;
  const amp = Math.min(1, alphaExcess + gExcess * 0.65) * 0.016;
  if (amp <= 1e-5) {
    out.x = 0;
    out.y = 0;
    return out;
  }
  out.x = (Math.sin(simTimeSec * 47.0) * 0.65 + Math.cos(simTimeSec * 83.0) * 0.35) * amp;
  out.y = (Math.cos(simTimeSec * 59.0) * 0.6 + Math.sin(simTimeSec * 97.0) * 0.4) * amp;
  return out;
}

/**
 * O(1) 镜像滑动窗口局部锚点航迹：
 * - 分配 2x 容量连续 Float32Array；满环推进仅写入 1 个新顶点并通过 addUpdateRange 局部上传 12 字节；
 * - 仅每经过 capacity 次采样或跨出 16km 锚点区才压缩一次，彻底消除每帧 O(N) 拷贝与整段 VBO 上传。
 */
export interface AnchoredTrail {
  readonly line: Line;
  readonly posAttr: BufferAttribute;
  readonly nedRing: Float64Array;
  readonly capacity: number;
  count: number;
  head: number;
  drawStart: number;
  lastN: number;
  lastE: number;
  lastD: number;
  anchorN: number;
  anchorE: number;
  anchorD: number;
  hasAnchor: boolean;
  fullUploadCount: number;
  partialUploadCount: number;
}

interface VehicleSlot {
  readonly pos: Vector3;
  readonly quat: Quaternion;
  readonly flameMesh: Mesh;
  readonly flameUniforms: AfterburnerPlumeUniforms;
  readonly trail: AnchoredTrail;
  visible: boolean;
}

interface SkyDomeRig {
  readonly mesh: Mesh;
  readonly uniforms: {
    uZenithColor: { value: Color };
    uMidColor: { value: Color };
    uHorizonColor: { value: Color };
    uGroundColor: { value: Color };
    uSunDir: { value: Vector3 };
  };
}

interface TerrainRig {
  readonly mesh: Mesh;
  readonly uniforms: {
    uMap: { value: Texture | null };
    uHasMap: { value: number };
    uHorizonColor: { value: Color };
    uSunDir: { value: Vector3 };
    uFogDensity: { value: number };
    uGridOpacity: { value: number };
    uTileOrigin: { value: Vector3 };
  };
}

const FIGHTER_TRAIL_POINTS = 200;
const WINGTIP_TRAIL_POINTS = 72;
const VEHICLE_TRAIL_POINTS = 150;
const TERRAIN_TILE_M = 800;
const CLOUD_WRAP_M = 16000;
const MAX_CLOUD_INSTANCES = 12;
const TRAIL_REANCHOR_DIST_M = 16000;
const SUN_DIR_WORLD = new Vector3(0.58, 0.56, 0.59).normalize();

const TEXTURE_SLOTS = [
  'map',
  'alphaMap',
  'roughnessMap',
  'metalnessMap',
  'emissiveMap',
  'normalMap',
  'bumpMap',
  'aoMap'
] as const;

export function disposeObjectTree(
  root: Object3D
): { geometries: number; materials: number; textures: number } {
  const geometries = new Set<BufferGeometry>();
  const materials = new Set<Material>();
  const textures = new Set<Texture>();

  root.traverse((obj) => {
    const meshLike = obj as {
      geometry?: BufferGeometry;
      material?: Material | Material[];
    };
    if (meshLike.geometry) {
      geometries.add(meshLike.geometry);
    }
    if (meshLike.material) {
      const list = Array.isArray(meshLike.material) ? meshLike.material : [meshLike.material];
      for (let i = 0; i < list.length; i++) {
        const mat = list[i]!;
        materials.add(mat);
        const rec = mat as unknown as Record<string, unknown>;
        for (let s = 0; s < TEXTURE_SLOTS.length; s++) {
          const tex = rec[TEXTURE_SLOTS[s]!];
          if (tex && typeof (tex as Texture).dispose === 'function') {
            textures.add(tex as Texture);
          }
        }
        // 同时清理自定义 ShaderMaterial uniforms 中引用的纹理
        const uniforms = (mat as ShaderMaterial).uniforms;
        if (uniforms && typeof uniforms === 'object') {
          for (const key in uniforms) {
            const val = uniforms[key]?.value;
            if (val && typeof (val as Texture).dispose === 'function' && (val as Texture).isTexture) {
              textures.add(val as Texture);
            }
          }
        }
      }
    }
  });

  for (const t of textures) t.dispose();
  for (const g of geometries) g.dispose();
  for (const m of materials) m.dispose();
  return { geometries: geometries.size, materials: materials.size, textures: textures.size };
}

export function nedDeltaToThree(
  dn: number,
  de: number,
  dd: number,
  out: Vector3
): Vector3 {
  return out.set(de, -dd, -dn);
}

export function nedQuatToThree(
  q0: number,
  q1: number,
  q2: number,
  q3: number,
  out: Quaternion
): Quaternion {
  return out.set(q2, -q3, -q1, q0).normalize();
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
 * 512x512 高清冷峻战区地貌纹理（深绿针叶林带、岩灰山脊、规整农田色块、干线公路脉络与精细颗粒肌理）
 * 启用三线性过滤（LinearMipmapLinearFilter）+ 各向异性过滤，消除中低空地面灰浆感。
 */
function createTerrainTexture(maxAnisotropy = 4): CanvasTexture | null {
  const size = 512;
  const pair = makeCanvas(size, size);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  // 冷峻高加索/高原基调（避免偏灰偏白）
  ctx.fillStyle = '#33423a';
  ctx.fillRect(0, 0, size, size);

  // 1. 宏观林地/草甸/岩脊地貌色块（高对比层次）
  const palette = [
    '#293b32',
    '#3e4d3b',
    '#4c5543',
    '#24332d',
    '#555a4a',
    '#36483e',
    '#5f614f',
    '#2d3d38'
  ];
  let seed = 918273;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed;
  };
  for (let i = 0; i < 120; i++) {
    const r0 = nextRand();
    const x = r0 % size;
    const y = (r0 >>> 9) % size;
    const w = 28 + ((r0 >>> 18) % 92);
    const h = 24 + ((r0 >>> 23) % 86);
    ctx.fillStyle = palette[i % palette.length]!;
    ctx.globalAlpha = 0.72;
    ctx.fillRect(x, y, w, h);
    if (x + w > size) ctx.fillRect(x - size, y, w, h);
    if (y + h > size) ctx.fillRect(x, y - size, w, h);
    if (x + w > size && y + h > size) ctx.fillRect(x - size, y - size, w, h);
  }

  // 2. 山脊斜坡明暗脉络与河谷暗带
  ctx.globalAlpha = 0.32;
  for (let i = 0; i < 18; i++) {
    const r0 = nextRand();
    const x0 = r0 % size;
    const y0 = (r0 >>> 10) % size;
    const len = 80 + ((r0 >>> 19) % 140);
    ctx.strokeStyle = i % 2 === 0 ? '#18221e' : '#747a66';
    ctx.lineWidth = 4 + (i % 4) * 2;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x0 + len, y0 + ((i % 3) - 1) * 44);
    ctx.stroke();
  }

  // 3. 清晰干线公路与农田田界脉络
  ctx.globalAlpha = 0.34;
  ctx.strokeStyle = '#8b8874';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const pos = i * 64 + 19;
    ctx.moveTo(0, pos + 0.5);
    ctx.lineTo(size, pos + 0.5);
    ctx.moveTo(pos + 0.5, 0);
    ctx.lineTo(pos + 0.5, size);
  }
  ctx.stroke();

  // 4. 高频细颗粒地貌微影（提供清晰锐利的低空速度纹理与高空质感）
  ctx.globalAlpha = 1;
  for (let i = 0; i < 4200; i++) {
    const r0 = nextRand();
    const x = r0 % size;
    const y = (r0 >>> 9) % size;
    ctx.fillStyle =
      i % 3 === 0
        ? 'rgba(12,18,15,0.30)'
        : i % 3 === 1
          ? 'rgba(176,188,162,0.16)'
          : 'rgba(24,38,30,0.22)';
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
 * 单 Pass 双频细节大气海天融合地形（合并地表 + 双频近远地貌 + 淡战术经纬网 + 单 Pass ACES = 1 Draw Call！）
 * - 中景宏观采样 + 近景精细采样叠加，打破高空灰浆平铺感并保持低空锐利度；
 * - 适度通透的冷蓝地平线薄雾，保留 2000~6000m 中空地貌清晰立体层次。
 */
function createAtmosphericTerrain(
  sunDir: Vector3,
  horizonColor: Color,
  gridOpacity: number,
  maxAnisotropy = 4
): TerrainRig {
  const groundTex = createTerrainTexture(maxAnisotropy);
  const geo = new PlaneGeometry(92000, 92000, 24, 24);
  geo.rotateX(-Math.PI / 2);

  const uniforms = {
    uMap: { value: groundTex },
    uHasMap: { value: groundTex ? 1.0 : 0.0 },
    uHorizonColor: { value: horizonColor.clone() },
    uSunDir: { value: sunDir.clone().normalize() },
    uFogDensity: { value: 0.000021 },
    uGridOpacity: { value: gridOpacity },
    uTileOrigin: { value: new Vector3(0, 0, 0) }
  };

  const mat = new ShaderMaterial({
    uniforms,
    vertexShader: `
      uniform vec3 uHorizonColor;
      uniform vec3 uSunDir;
      uniform float uFogDensity;
      uniform float uGridOpacity;
      uniform vec3 uTileOrigin;
      varying vec2 vWorldXZ;
      varying vec3 vHazeCol;
      varying float vFogMix;
      varying float vDetailFade;
      varying float vGridFade;
      varying float vGridLineW;
      varying float vMacroShade;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vec3 toVert = wp.xyz - cameraPosition;
        float dist = length(toVert);
        vec3 viewDir = toVert / max(dist, 0.001);

        vec2 wxz = wp.xz + uTileOrigin.xz;
        vWorldXZ = wxz;
        // 宏观山脊与河谷明暗起伏（零额外纹理开销）
        float ridgeA = sin(wxz.x * 0.00034 + cos(wxz.y * 0.00027) * 1.4);
        float ridgeB = cos(wxz.y * 0.00046 - wxz.x * 0.00021);
        vMacroShade = 0.86 + 0.22 * (0.55 * ridgeA + 0.45 * ridgeB);

        float sunAmt = max(dot(viewDir, uSunDir), 0.0);
        float s2 = sunAmt * sunAmt;
        vHazeCol = uHorizonColor + vec3(0.18, 0.14, 0.08) * (s2 * s2 * s2);

        float fd = uFogDensity * dist;
        float expFog = 1.0 - 1.0 / (1.0 + fd * (1.0 + 0.45 * fd));
        float horizonBlend = smoothstep(30000.0, 45000.0, dist);
        vFogMix = clamp(max(expFog, horizonBlend), 0.0, 1.0);

        vDetailFade = clamp(1.0 - smoothstep(1800.0, 13500.0, dist), 0.0, 1.0);
        vGridFade = clamp(1.0 - dist * 0.00008, 0.0, 1.0) * uGridOpacity;
        vGridLineW = clamp(dist * 0.0011, 1.0, 5.5);

        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform float uHasMap;
      varying vec2 vWorldXZ;
      varying vec3 vHazeCol;
      varying float vFogMix;
      varying float vDetailFade;
      varying float vGridFade;
      varying float vGridLineW;
      varying float vMacroShade;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 col = vec3(0.22, 0.30, 0.25);
        if (uHasMap > 0.5) {
          // 双频细节采样：中景宏观地貌色块（山脊/林地/路网）+ 近景精细肌理叠加
          vec3 macroCol = texture2D(uMap, vWorldXZ * 0.00042).rgb;
          vec3 detailCol = texture2D(uMap, vWorldXZ * 0.00215).rgb;
          vec3 mixed = mix(macroCol, macroCol * (0.58 + detailCol * 1.18), 0.38 + 0.52 * vDetailFade);
          col = mixed * vMacroShade * 1.16;
        }

        if (vGridFade > 0.015) {
          vec2 g = abs(fract(vWorldXZ * 0.002 - 0.5) - 0.5) * 500.0;
          float lineMask = 1.0 - smoothstep(0.0, vGridLineW, min(g.x, g.y));
          col = mix(col, vec3(0.42, 0.58, 0.54), lineMask * vGridFade * 0.45);
        }

        col = mix(col, vHazeCol, vFogMix);
        col = acesToneMap(col * 1.06);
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
 * 预烘焙 512x1024 军用跑道高细节纹理（沥青磨损 + 接地区重胎痕 + 边线 + 斑马入口 + 瞄准点 + 中心虚线 + 36/18 编号 = 仅 1 DC！）
 * 开启三线性与各向异性过滤，低仰角进近标线锐利不发糊。
 */
function createBakedRunwayTexture(maxAnisotropy = 4): CanvasTexture | null {
  const pair = makeCanvas(512, 1024);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  // 跑道沥青底色与两侧肩带过渡
  const grad = ctx.createLinearGradient(0, 0, 512, 0);
  grad.addColorStop(0.0, '#4a5258');
  grad.addColorStop(0.07, '#343b43');
  grad.addColorStop(0.5, '#2d333b');
  grad.addColorStop(0.93, '#343b43');
  grad.addColorStop(1.0, '#4a5258');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 1024);

  // 水泥板块伸缩缝
  ctx.strokeStyle = 'rgba(14, 18, 22, 0.45)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let y = 0; y < 1024; y += 32) {
    ctx.moveTo(28, y + 0.5);
    ctx.lineTo(484, y + 0.5);
  }
  for (let x = 64; x < 512; x += 64) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, 1024);
  }
  ctx.stroke();

  // 接地区双侧起落架橡胶胎痕（两端最重，向中段柔和渐消）
  let seed = 314159;
  for (let i = 0; i < 240; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const lane = i % 2 === 0 ? 228 : 284;
    const x = lane + ((seed % 34) - 17);
    const endPick = (seed >>> 7) & 1;
    const yOff = (seed >>> 9) % 240;
    const y = endPick === 0 ? 740 + yOff : 40 + yOff;
    const h = 24 + ((seed >>> 17) % 64);
    ctx.fillStyle = 'rgba(10, 12, 16, 0.24)';
    ctx.fillRect(x, y, 3, h);
  }

  // 军用跑道高可见白标线
  ctx.fillStyle = '#d5dde6';
  // 左右连续边线
  ctx.fillRect(34, 10, 8, 1004);
  ctx.fillRect(470, 10, 8, 1004);

  // 两端跑道入口斑马钢琴键
  for (const baseY of [26, 948]) {
    for (let k = -4; k <= 4; k++) {
      if (k === 0) continue;
      ctx.fillRect(256 + k * 42 - 11, baseY, 22, 50);
    }
  }

  // 两端瞄准点粗白块（Touchdown Aiming Point）
  for (const aimY of [168, 796]) {
    ctx.fillRect(132, aimY, 44, 60);
    ctx.fillRect(336, aimY, 44, 60);
  }

  // 中心虚线
  for (let y = 110; y < 914; y += 54) {
    ctx.fillRect(251, y, 10, 28);
  }

  // 南端 "36" 跑道编号
  ctx.font = '700 42px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#cfd8e2';
  ctx.fillText('36', 256, 908);
  ctx.fillText('18', 256, 116);

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.magFilter = LinearFilter;
  tex.anisotropy = Math.min(4, Math.max(1, maxAnisotropy));
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * 2 Draw Call 高细节军用基地跑道：
 * - DC #1：预烘焙 512×1024 跑道主面（含全部标线/胎痕/编号）
 * - DC #2：跑道两侧助航灯 + 军用掩体机堡 + 空管指挥塔台（全部合批为 1 个顶点色 Mesh！）
 */
function createRunwayGroup(maxAnisotropy = 4): Group {
  const group = new Group();
  const runwayLen = 3200;
  const runwayWidth = 58;

  const runwayTex = createBakedRunwayTexture(maxAnisotropy);
  const asphaltGeo = new PlaneGeometry(runwayWidth, runwayLen);
  asphaltGeo.rotateX(-Math.PI / 2);
  const asphaltMat = new MeshBasicMaterial({
    color: 0xd4dde5,
    map: runwayTex ?? undefined,
    fog: true
  });
  const asphalt = new Mesh(asphaltGeo, asphaltMat);
  asphalt.position.set(0, 0.05, -runwayLen * 0.45);
  group.add(asphalt);

  // 合批助航灯 + 军用斜顶掩体机堡 + 指挥塔台为 1 个 Mesh
  const propParts: StaticGeoPart[] = [];
  const m = new Matrix4();
  const lampCountSide = 20;
  for (let i = 0; i < lampCountSide; i++) {
    const z = 140 - i * 160;
    const isEnd = i === 0 || i === lampCountSide - 1;
    const col = isEnd ? 0x52ff98 : 0xffe49c;
    for (const side of [-1, 1]) {
      m.makeTranslation(side * (runwayWidth * 0.54), 0.3, z);
      propParts.push({
        geometry: new BoxGeometry(0.75, 0.52, 0.75),
        matrix: m.clone(),
        color: col,
        metalness: 0.1
      });
    }
  }

  // 军用加固掩体机堡（HAS）与塔台
  const hangars = [
    { x: 102, z: -120, sx: 36, sy: 13, sz: 44 },
    { x: 102, z: -210, sx: 36, sy: 13, sz: 44 },
    { x: 102, z: -300, sx: 36, sy: 13, sz: 44 },
    { x: -112, z: -560, sx: 42, sy: 12, sz: 34 },
    { x: 108, z: -920, sx: 48, sy: 12, sz: 38 }
  ];
  for (const h of hangars) {
    m.makeTranslation(h.x, h.sy * 0.5, h.z);
    propParts.push({
      geometry: new BoxGeometry(h.sx, h.sy, h.sz),
      matrix: m.clone(),
      color: 0x56606b,
      metalness: 0.15
    });
    // 深色机库屋顶与机库大门暗槽
    m.makeTranslation(h.x, h.sy + 0.6, h.z);
    propParts.push({
      geometry: new BoxGeometry(h.sx * 1.03, 1.2, h.sz * 1.02),
      matrix: m.clone(),
      color: 0x3b444e,
      metalness: 0.25
    });
    m.makeTranslation(h.x - Math.sign(h.x) * (h.sx * 0.505), h.sy * 0.36, h.z);
    propParts.push({
      geometry: new BoxGeometry(0.4, h.sy * 0.72, h.sz * 0.62),
      matrix: m.clone(),
      color: 0x1b2128,
      metalness: 0.1
    });
  }

  // 塔台底座 + 反光玻璃指挥层
  m.makeTranslation(84, 13, -430);
  propParts.push({
    geometry: new BoxGeometry(11, 26, 11),
    matrix: m.clone(),
    color: 0x626e7a,
    metalness: 0.2
  });
  m.makeTranslation(84, 28, -430);
  propParts.push({
    geometry: new BoxGeometry(15, 5, 15),
    matrix: m.clone(),
    color: 0x26445c,
    metalness: 0.72
  });
  m.makeTranslation(84, 31.2, -430);
  propParts.push({
    geometry: new BoxGeometry(16.5, 1.4, 16.5),
    matrix: m.clone(),
    color: 0x3a434d,
    metalness: 0.3
  });

  const mergedPropsGeo = mergeStaticGeometries(propParts, true);
  // 拷贝 aColorMetal.rgb 到标准 vertexColors(color) 属性供 MeshBasicMaterial 零光照极速绘制
  const cmAttr = mergedPropsGeo.getAttribute('aColorMetal');
  const vCols = new Float32Array(cmAttr.count * 3);
  for (let i = 0; i < cmAttr.count; i++) {
    vCols[i * 3] = cmAttr.getX(i);
    vCols[i * 3 + 1] = cmAttr.getY(i);
    vCols[i * 3 + 2] = cmAttr.getZ(i);
  }
  mergedPropsGeo.setAttribute('color', new BufferAttribute(vCols, 3));
  const propsMesh = new Mesh(
    mergedPropsGeo,
    new MeshBasicMaterial({ vertexColors: true, fog: true })
  );
  group.add(propsMesh);

  return group;
}

/**
 * 128x128 向阳立体体积云纹理（冷白亮顶 + 柔和蓝灰暗底，消除单调灰白块感）
 */
function createCloudPuffTexture(): CanvasTexture | null {
  const pair = makeCanvas(128, 128);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  ctx.clearRect(0, 0, 128, 128);
  const puffs = [
    { x: 64, y: 74, r: 40, top: [204, 218, 232], a: 0.36 },
    { x: 44, y: 68, r: 34, top: [224, 234, 244], a: 0.44 },
    { x: 86, y: 66, r: 35, top: [226, 236, 246], a: 0.45 },
    { x: 62, y: 50, r: 36, top: [248, 251, 255], a: 0.58 },
    { x: 48, y: 54, r: 28, top: [245, 249, 254], a: 0.48 },
    { x: 78, y: 52, r: 28, top: [250, 252, 255], a: 0.5 }
  ];
  for (const p of puffs) {
    const g = ctx.createRadialGradient(p.x, p.y - p.r * 0.18, 4, p.x, p.y, p.r);
    g.addColorStop(0, `rgba(${p.top[0]}, ${p.top[1]}, ${p.top[2]}, ${p.a})`);
    g.addColorStop(0.55, `rgba(210, 224, 238, ${(p.a * 0.48).toFixed(3)})`);
    g.addColorStop(1, 'rgba(186, 206, 226, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Early-Z 深度后置片元级瑞利 + Mie 太阳眩光天空穹顶（renderOrder=100 + LessEqualDepth）：
 * - 仅对未被地表/战机遮挡的天空像素执行片元着色，保留 Early-Z 零浪费优势；
 * - 片元级精确计算瑞利天顶梯度、地平线暖冷散射过渡与锐利太阳日盘/Mie 辉光，彻底告别低面数顶点插值条带。
 */
function createSkyDome(): SkyDomeRig {
  const uniforms = {
    uZenithColor: { value: new Color(0x0a2960) },
    uMidColor: { value: new Color(0x2b6cb8) },
    uHorizonColor: { value: new Color(0x9bc4e2) },
    uGroundColor: { value: new Color(0x3a4d4c) },
    uSunDir: { value: SUN_DIR_WORLD.clone() }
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
          float horizonBand = 1.0 / (1.0 + h * 10.0);
          col += vec3(0.22, 0.17, 0.10) * (s2 * s2 * sunDot) * (0.30 + 0.70 * horizonBand);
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
      varying vec3 vSkyBase;
      varying vec3 vDir;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 col = vSkyBase;
        if (vDir.y > -0.02) {
          float sunDot = max(dot(normalize(vDir), uSunDir), 0.0);
          float s2 = sunDot * sunDot;
          float s4 = s2 * s2;
          float s16 = s4 * s4 * s4 * s4;
          col += vec3(1.05, 0.94, 0.78) * s16 * 0.36;
          float sunDisc = smoothstep(0.9982, 0.9994, sunDot);
          col += vec3(1.3, 1.24, 1.12) * sunDisc * 1.4;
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

function createCloudDeck(): InstancedMesh {
  const cloudTex = createCloudPuffTexture();
  const geo = new PlaneGeometry(1, 1);
  geo.rotateX(-Math.PI / 2);
  const mat = new MeshBasicMaterial({
    color: 0xeef4fa,
    map: cloudTex ?? undefined,
    transparent: true,
    opacity: 0.72,
    alphaTest: 0.05,
    depthWrite: false,
    side: DoubleSide,
    fog: true
  });

  const mesh = new InstancedMesh(geo, mat, MAX_CLOUD_INSTANCES);
  const m = new Matrix4();
  const pos = new Vector3();
  const quat = new Quaternion();
  const scl = new Vector3();
  const up = new Vector3(0, 1, 0);

  let seed = 202607;
  for (let i = 0; i < MAX_CLOUD_INSTANCES; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const fx = (seed % 1000) / 1000 - 0.5;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const fz = (seed % 1000) / 1000 - 0.5;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const fy = (seed % 1000) / 1000;
    const size = 560 + ((seed >>> 12) % 580);
    const aspect = 0.66 + ((seed >>> 20) % 52) / 100;

    pos.set(fx * CLOUD_WRAP_M, 1350 + fy * 1250, fz * CLOUD_WRAP_M);
    quat.setFromAxisAngle(up, ((seed >>> 6) % 360) * (Math.PI / 180));
    scl.set(size, 1, size * aspect);
    m.compose(pos, quat, scl);
    mesh.setMatrixAt(i, m);
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.frustumCulled = false;
  return mesh;
}

export function createAnchoredTrail(capacity: number, color: number, opacity: number): AnchoredTrail {
  const positions = new Float32Array(capacity * 2 * 3);
  const geo = new BufferGeometry();
  const posAttr = new BufferAttribute(positions, 3);
  posAttr.setUsage(DynamicDrawUsage);
  geo.setAttribute('position', posAttr);
  geo.setDrawRange(0, 0);

  const line = new Line(
    geo,
    new LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false })
  );
  line.frustumCulled = false;

  return {
    line,
    posAttr,
    nedRing: new Float64Array(capacity * 3),
    capacity,
    count: 0,
    head: 0,
    drawStart: 0,
    lastN: Number.NaN,
    lastE: Number.NaN,
    lastD: Number.NaN,
    anchorN: 0,
    anchorE: 0,
    anchorD: 0,
    hasAnchor: false,
    fullUploadCount: 0,
    partialUploadCount: 0
  };
}

export function resetAnchoredTrail(trail: AnchoredTrail): void {
  trail.count = 0;
  trail.head = 0;
  trail.drawStart = 0;
  trail.lastN = Number.NaN;
  trail.lastE = Number.NaN;
  trail.lastD = Number.NaN;
  trail.hasAnchor = false;
  trail.line.geometry.setDrawRange(0, 0);
}

export function appendAndSyncAnchoredTrail(
  trail: AnchoredTrail,
  pN: number,
  pE: number,
  pD: number,
  minStepM: number,
  originN: number,
  originE: number,
  originD: number,
  emitSample = true
): void {
  let needsFullRebuild = false;

  if (emitSample) {
    const minStepSq = minStepM * minStepM;
    const dn = pN - trail.lastN;
    const de = pE - trail.lastE;
    const dd = pD - trail.lastD;
    if (!Number.isFinite(trail.lastN) || dn * dn + de * de + dd * dd >= minStepSq) {
      trail.lastN = pN;
      trail.lastE = pE;
      trail.lastD = pD;
      if (!trail.hasAnchor) {
        trail.anchorN = pN;
        trail.anchorE = pE;
        trail.anchorD = pD;
        trail.hasAnchor = true;
      }

      const ringIdx = trail.head * 3;
      trail.nedRing[ringIdx] = pN;
      trail.nedRing[ringIdx + 1] = pE;
      trail.nedRing[ringIdx + 2] = pD;
      trail.head = (trail.head + 1) % trail.capacity;

      const arr = trail.posAttr.array as Float32Array;
      const vx = pE - trail.anchorE;
      const vy = -(pD - trail.anchorD);
      const vz = -(pN - trail.anchorN);

      if (trail.count < trail.capacity) {
        const writeIdx = trail.drawStart + trail.count;
        const dst = writeIdx * 3;
        arr[dst] = vx;
        arr[dst + 1] = vy;
        arr[dst + 2] = vz;
        trail.count++;
        trail.posAttr.clearUpdateRanges();
        trail.posAttr.addUpdateRange(dst, 3);
        trail.posAttr.needsUpdate = true;
        trail.partialUploadCount++;
        trail.line.geometry.setDrawRange(trail.drawStart, trail.count >= 2 ? trail.count : 0);
      } else {
        const writeIdx = trail.drawStart + trail.count;
        if (writeIdx >= trail.capacity * 2) {
          arr.copyWithin(0, (trail.drawStart + 1) * 3, writeIdx * 3);
          const dst = (trail.capacity - 1) * 3;
          arr[dst] = vx;
          arr[dst + 1] = vy;
          arr[dst + 2] = vz;
          trail.drawStart = 0;
          trail.posAttr.clearUpdateRanges();
          trail.posAttr.addUpdateRange(0, trail.capacity * 3);
          trail.posAttr.needsUpdate = true;
          trail.fullUploadCount++;
          trail.line.geometry.setDrawRange(0, trail.count);
        } else {
          const dst = writeIdx * 3;
          arr[dst] = vx;
          arr[dst + 1] = vy;
          arr[dst + 2] = vz;
          trail.drawStart++;
          trail.posAttr.clearUpdateRanges();
          trail.posAttr.addUpdateRange(dst, 3);
          trail.posAttr.needsUpdate = true;
          trail.partialUploadCount++;
          trail.line.geometry.setDrawRange(trail.drawStart, trail.count);
        }
      }
    }
  }

  if (trail.count < 2) {
    trail.line.geometry.setDrawRange(0, 0);
    return;
  }

  const offN = originN - trail.anchorN;
  const offE = originE - trail.anchorE;
  const offD = originD - trail.anchorD;
  if (
    Math.abs(offN) > TRAIL_REANCHOR_DIST_M ||
    Math.abs(offE) > TRAIL_REANCHOR_DIST_M ||
    Math.abs(offD) > TRAIL_REANCHOR_DIST_M
  ) {
    trail.anchorN = originN;
    trail.anchorE = originE;
    trail.anchorD = originD;
    needsFullRebuild = true;
  }

  if (needsFullRebuild) {
    const arr = trail.posAttr.array as Float32Array;
    const cap = trail.capacity;
    const start = (trail.head - trail.count + cap) % cap;
    const aN = trail.anchorN;
    const aE = trail.anchorE;
    const aD = trail.anchorD;
    for (let i = 0; i < trail.count; i++) {
      const src = ((start + i) % cap) * 3;
      const dst = i * 3;
      arr[dst] = trail.nedRing[src + 1]! - aE;
      arr[dst + 1] = -(trail.nedRing[src + 2]! - aD);
      arr[dst + 2] = -(trail.nedRing[src]! - aN);
    }
    trail.drawStart = 0;
    trail.posAttr.clearUpdateRanges();
    trail.posAttr.addUpdateRange(0, trail.count * 3);
    trail.posAttr.needsUpdate = true;
    trail.fullUploadCount++;
    trail.line.geometry.setDrawRange(0, trail.count);
  }

  trail.line.position.set(
    trail.anchorE - originE,
    -(trail.anchorD - originD),
    -(trail.anchorN - originN)
  );
}

/**
 * 1 Draw Call 合批战术目标标记（菱形信标 + 水平扫描环）
 */
function createMergedTargetMarker(): Mesh {
  const ringGeo = new RingGeometry(15, 18.5, 16);
  ringGeo.rotateX(Math.PI / 2);
  const geo = mergeStaticGeometries(
    [
      { geometry: new OctahedronGeometry(10, 0), color: 0xe84855, metalness: 0.2 },
      { geometry: ringGeo, color: 0xff6b7a, metalness: 0.2 }
    ],
    true
  );
  const cm = geo.getAttribute('aColorMetal');
  const vCols = new Float32Array(cm.count * 3);
  for (let i = 0; i < cm.count; i++) {
    vCols[i * 3] = cm.getX(i);
    vCols[i * 3 + 1] = cm.getY(i);
    vCols[i * 3 + 2] = cm.getZ(i);
  }
  geo.setAttribute('color', new BufferAttribute(vCols, 3));
  return new Mesh(geo, new MeshBasicMaterial({ vertexColors: true, side: DoubleSide, fog: true }));
}

/**
 * 极轻量化军工战术 3D 渲染管线（DCS Lite 质感 + 70% Draw Call 瘦身）：
 * - 三机型静态机身 1 DC 合批 + 菲涅尔金属蒙皮/镀膜座舱盖 Shader + 单 DC 程序化马赫钻石尾焰；
 * - 全部验证弹 InstancedMesh 1 DC + 目标 1 DC + 跑道 2 DC + 大气透视融天地表 1 DC；
 * - Early-Z 后置片元瑞利天空 + O(1) 局部上传航迹 + 座舱风挡与大迎角抖振 + 零堆分配热路径。
 */
export class FlightScene {
  private readonly container: HTMLElement;
  private readonly renderer: WebGLRenderer | null;
  private readonly scene: Scene;
  private readonly camera: PerspectiveCamera;
  private readonly fog: FogExp2;

  private readonly skyDome: SkyDomeRig;
  private readonly terrain: TerrainRig;
  private readonly runwayGroup: Group;
  private readonly cloudDeck: InstancedMesh;

  private readonly skinTextureCache = new Map<AirframeKind, CanvasTexture>();

  private fighterRig: FighterRig | null = null;
  private missileInstancedMesh: InstancedMesh | null = null;
  private missileMat: ShaderMaterial | null = null;
  private vehicleSlots: VehicleSlot[] = [];
  private targetMarkers: Mesh[] = [];
  private currentMeta: ScenarioRuntimeMeta | null = null;

  private readonly fighterTrail: AnchoredTrail;
  private readonly wingtipTrails: readonly [AnchoredTrail, AnchoredTrail];

  private qualityTier: RenderQualityTier = 'standard';
  private isMobileViewport = false;
  private qualityProfile: RenderQualityProfile;
  private drsScale = 1.0;
  private appliedPixelRatio = 1.0;
  private lastDrsAdjustMs = 0;
  private drsSlowStreak = 0;
  private readonly hardwareAnisotropy: number;
  private readonly antialiasEnabled: boolean;

  private cameraMode: CameraMode = 'chase';
  private orbitYaw = 0.48;
  private orbitPitch = 0.24;
  private orbitDistance = 26;
  private chaseDistance = 21;
  private pointerDown = false;
  private lastPointerX = 0;
  private lastPointerY = 0;

  private lastRenderedSeq = -1;
  private sceneDirty = true;

  // 预分配热路径临时对象（严格零 GC）
  private readonly tmpVecA = new Vector3();
  private readonly tmpVecB = new Vector3();
  private readonly tmpCamPos = new Vector3();
  private readonly tmpCamTarget = new Vector3();
  private readonly tmpCamUp = new Vector3(0, 1, 0);
  private readonly tmpProj = new Vector3();
  private readonly tmpCamForward = new Vector3();
  private readonly tmpMat4 = new Matrix4();
  private readonly tmpScaleOne = new Vector3(1, 1, 1);
  private readonly tmpScaleZero = new Vector3(0, 0, 0);
  private readonly tmpBuffet = { x: 0, y: 0 };
  private readonly smoothCamOffset = new Vector3(0, 5.2, 21);
  private readonly benchPixelBuf = new Uint8Array(4);
  private timerExt: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null = null;
  private pendingGpuQueries: WebGLQuery[] = [];
  private gpuMsEma: number | null = null;

  private readonly lowZenith = new Color(0x0a2960);
  private readonly highZenith = new Color(0x030c20);
  private readonly lowMid = new Color(0x2b6cb8);
  private readonly highMid = new Color(0x0f356b);
  private readonly lowHorizon = new Color(0x9bc4e2);
  private readonly highHorizon = new Color(0x4d7fb2);
  private readonly lowFog = new Color(0x94bede);
  private readonly highFog = new Color(0x3d6d9e);

  private readonly onPointerDownBound: (e: PointerEvent) => void;
  private readonly onPointerMoveBound: (e: PointerEvent) => void;
  private readonly onPointerUpBound: () => void;
  private readonly onWheelBound: (e: WheelEvent) => void;
  private readonly onContextLostBound: (ev: Event) => void;
  private readonly onContextRestoredBound: () => void;

  constructor(container: HTMLElement, initialQuality: RenderQualityTier = 'standard') {
    this.container = container;
    this.qualityTier = initialQuality;
    this.isMobileViewport =
      typeof window !== 'undefined' && (window.innerWidth <= 980 || window.innerHeight <= 520);
    this.qualityProfile = resolveQualityProfile(this.qualityTier, this.isMobileViewport);

    let renderer: WebGLRenderer | null = null;
    this.onContextLostBound = (ev: Event) => {
      ev.preventDefault();
      if (this.renderer) {
        this.renderer.domElement.style.display = 'none';
      }
    };
    this.onContextRestoredBound = () => {
      if (this.renderer) {
        this.renderer.domElement.style.display = 'block';
        this.sceneDirty = true;
      }
    };

    try {
      const canvas = document.createElement('canvas');
      const glOpts: WebGLContextAttributes = {
        antialias: this.qualityProfile.antialias,
        alpha: false,
        depth: true,
        stencil: false,
        powerPreference: 'high-performance'
      };
      const gl = canvas.getContext('webgl2', glOpts) ?? canvas.getContext('webgl', glOpts);
      if (gl) {
        renderer = new WebGLRenderer({
          canvas,
          context: gl,
          antialias: this.qualityProfile.antialias,
          powerPreference: 'high-performance',
          alpha: false,
          stencil: false
        });
        const initRatio = Math.min(window.devicePixelRatio || 1, this.qualityProfile.maxPixelRatio);
        this.appliedPixelRatio = initRatio;
        renderer.setPixelRatio(initRatio);
        renderer.setSize(container.clientWidth || 1280, container.clientHeight || 720, false);
        renderer.toneMapping = NoToneMapping;
        renderer.domElement.style.width = '100%';
        renderer.domElement.style.height = '100%';
        renderer.domElement.style.display = 'block';
        renderer.domElement.addEventListener('webglcontextlost', this.onContextLostBound);
        renderer.domElement.addEventListener('webglcontextrestored', this.onContextRestoredBound);
        container.appendChild(renderer.domElement);
        if (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext) {
          this.timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2') as {
            TIME_ELAPSED_EXT: number;
            GPU_DISJOINT_EXT: number;
          } | null;
        }
      }
    } catch {
      renderer = null;
    }
    this.renderer = renderer;
    const maxCapAniso = renderer ? renderer.capabilities.getMaxAnisotropy() : 1;
    this.hardwareAnisotropy = Math.min(this.qualityProfile.anisotropy, Math.max(1, maxCapAniso));
    const ctxAttrs = renderer ? renderer.getContext().getContextAttributes() : null;
    this.antialiasEnabled = Boolean(ctxAttrs?.antialias);

    this.scene = new Scene();
    this.scene.background = new Color(0x2b6cb8);
    this.fog = new FogExp2(0x94bede, 0.000021);
    this.scene.fog = this.fog;

    this.camera = new PerspectiveCamera(
      56,
      (container.clientWidth || 1280) / Math.max(1, container.clientHeight || 720),
      0.28,
      58000
    );

    this.skyDome = createSkyDome();
    this.scene.add(this.skyDome.mesh);

    this.terrain = createAtmosphericTerrain(
      SUN_DIR_WORLD,
      this.lowHorizon,
      this.qualityProfile.terrainGridOpacity,
      this.hardwareAnisotropy
    );
    this.scene.add(this.terrain.mesh);

    this.runwayGroup = createRunwayGroup(this.hardwareAnisotropy);
    this.scene.add(this.runwayGroup);

    this.cloudDeck = createCloudDeck();
    this.cloudDeck.count = this.qualityProfile.cloudCount;
    this.scene.add(this.cloudDeck);

    this.fighterTrail = createAnchoredTrail(FIGHTER_TRAIL_POINTS, 0xd8ecff, 0.48);
    this.scene.add(this.fighterTrail.line);

    const leftTipTrail = createAnchoredTrail(WINGTIP_TRAIL_POINTS, 0xf2f7fc, 0.46);
    const rightTipTrail = createAnchoredTrail(WINGTIP_TRAIL_POINTS, 0xf2f7fc, 0.46);
    this.wingtipTrails = [leftTipTrail, rightTipTrail];
    this.scene.add(leftTipTrail.line);
    this.scene.add(rightTipTrail.line);

    for (let i = 0; i < MAX_TELEMETRY_TARGETS; i++) {
      const m = createMergedTargetMarker();
      m.visible = false;
      this.scene.add(m);
      this.targetMarkers.push(m);
    }

    this.onPointerDownBound = (e: PointerEvent) => {
      if (e.button !== 0) return;
      this.pointerDown = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    };
    this.onPointerMoveBound = (e: PointerEvent) => {
      if (!this.pointerDown) return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      if (this.cameraMode === 'orbit') {
        this.orbitYaw -= dx * 0.007;
        this.orbitPitch = Math.max(-1.25, Math.min(1.25, this.orbitPitch + dy * 0.006));
        this.sceneDirty = true;
      }
    };
    this.onPointerUpBound = () => {
      this.pointerDown = false;
    };
    this.onWheelBound = (e: WheelEvent) => {
      const factor = 1 + Math.sign(e.deltaY) * 0.1;
      if (this.cameraMode === 'orbit') {
        this.orbitDistance = Math.max(10, Math.min(180, this.orbitDistance * factor));
        this.sceneDirty = true;
      } else if (this.cameraMode === 'chase') {
        this.chaseDistance = Math.max(12, Math.min(90, this.chaseDistance * factor));
        this.sceneDirty = true;
      }
    };

    const el = this.renderer?.domElement ?? container;
    el.addEventListener('pointerdown', this.onPointerDownBound);
    window.addEventListener('pointermove', this.onPointerMoveBound);
    window.addEventListener('pointerup', this.onPointerUpBound);
    window.addEventListener('pointercancel', this.onPointerUpBound);
    el.addEventListener('wheel', this.onWheelBound, { passive: true });
  }

  public getDrsScale(): number {
    return this.drsScale;
  }

  public getRenderInfo(): SceneRenderInfo {
    const info = this.renderer?.info;
    return {
      calls: info?.render.calls ?? 0,
      triangles: info?.render.triangles ?? 0,
      geometries: info?.memory.geometries ?? 0,
      textures: info?.memory.textures ?? 0,
      drsScale: this.drsScale,
      gpuMs: this.gpuMsEma,
      antialias: this.antialiasEnabled,
      anisotropy: this.hardwareAnisotropy
    };
  }

  /**
   * 绕过屏幕 60Hz VSync 限制的真机无锁压测：
   * 每帧末尾执行 1x1 gl.readPixels 强制移动 TBDR GPU（Adreno/Mali）真实完成瓦片光栅化，
   * 杜绝驱动合并丢弃连续 clear 帧导致的虚假高帧率。
   */
  public runUncappedBenchmark(
    onHudStep?: () => void,
    durationMs = 360,
    maxFrames = 60
  ): { fps: number; frames: number; msPerFrame: number } {
    if (!this.renderer) {
      return { fps: 0, frames: 0, msPerFrame: 0 };
    }
    const gl = this.renderer.getContext();
    this.renderer.render(this.scene, this.camera);
    if (onHudStep) onHudStep();
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.benchPixelBuf);

    const t0 = performance.now();
    let frames = 0;
    while (frames < maxFrames) {
      this.renderer.render(this.scene, this.camera);
      if (onHudStep) onHudStep();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.benchPixelBuf);
      frames++;
      if (performance.now() - t0 >= durationMs) {
        break;
      }
    }
    const elapsed = Math.max(0.1, performance.now() - t0);
    return {
      fps: (frames * 1000) / elapsed,
      frames,
      msPerFrame: elapsed / Math.max(1, frames)
    };
  }

  private pollGpuTimerQueries(gl: WebGL2RenderingContext): void {
    const ext = this.timerExt;
    if (!ext || this.pendingGpuQueries.length === 0) return;
    const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT);
    while (this.pendingGpuQueries.length > 0) {
      const q = this.pendingGpuQueries[0]!;
      const available = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
      if (!available) break;
      this.pendingGpuQueries.shift();
      if (!disjoint) {
        const ns = Number(gl.getQueryParameter(q, gl.QUERY_RESULT));
        if (Number.isFinite(ns) && ns > 0) {
          const ms = ns / 1e6;
          this.gpuMsEma = this.gpuMsEma === null ? ms : this.gpuMsEma * 0.7 + ms * 0.3;
        }
      }
      gl.deleteQuery(q);
    }
  }

  /**
   * 清晰度优先自适应 DRS：
   * - 60 FPS 满帧下严禁主动降分辨率（drsScale 恒为 1.0）；
   * - 仅当帧间隔连续 3 个检查周期（~2.1s）持续劣于 21ms（即真实帧率持续掉出 48 FPS）才温和介入，下限不低于 0.72。
   */
  public updateAdaptivePerformance(frameIntervalEmaMs: number, nowMs: number): void {
    if (nowMs - this.lastDrsAdjustMs < 700) return;
    if (frameIntervalEmaMs > 21) {
      this.drsSlowStreak++;
      if (this.drsSlowStreak < 3) {
        this.lastDrsAdjustMs = nowMs;
        return;
      }
    } else {
      this.drsSlowStreak = 0;
    }
    const nextScale = computeAdaptiveRenderScale(this.drsScale, frameIntervalEmaMs, 0.72, 1.0);
    if (Math.abs(nextScale - this.drsScale) < 0.03) return;
    this.lastDrsAdjustMs = nowMs;
    this.drsScale = nextScale;
    this.applyEffectivePixelRatio();
    if (this.drsScale < 0.78) {
      this.cloudDeck.count = Math.min(4, this.qualityProfile.cloudCount);
    } else {
      this.cloudDeck.count = this.qualityProfile.cloudCount;
    }
  }

  private applyEffectivePixelRatio(): void {
    if (!this.renderer) return;
    const dpr = window.devicePixelRatio || 1;
    const baseRatio = Math.min(dpr, this.qualityProfile.maxPixelRatio);
    const targetRatio = Math.max(0.72, Number((baseRatio * this.drsScale).toFixed(2)));
    if (Math.abs(targetRatio - this.appliedPixelRatio) >= 0.05) {
      this.appliedPixelRatio = targetRatio;
      this.renderer.setPixelRatio(targetRatio);
      this.sceneDirty = true;
    }
  }

  public setQualityTier(tier: RenderQualityTier): void {
    if (this.qualityTier === tier) return;
    this.qualityTier = tier;
    this.applyQualityProfile();
  }

  public getQualityTier(): RenderQualityTier {
    return this.qualityTier;
  }

  private applyQualityProfile(): void {
    this.qualityProfile = resolveQualityProfile(this.qualityTier, this.isMobileViewport);
    this.applyEffectivePixelRatio();
    this.cloudDeck.count =
      this.drsScale < 0.78
        ? Math.min(4, this.qualityProfile.cloudCount)
        : this.qualityProfile.cloudCount;
    this.terrain.uniforms.uGridOpacity.value = this.qualityProfile.terrainGridOpacity;
    if (!this.qualityProfile.enableWingtipTrails) {
      resetAnchoredTrail(this.wingtipTrails[0]);
      resetAnchoredTrail(this.wingtipTrails[1]);
      this.wingtipTrails[0].line.visible = false;
      this.wingtipTrails[1].line.visible = false;
    } else {
      this.wingtipTrails[0].line.visible = true;
      this.wingtipTrails[1].line.visible = true;
    }
    this.sceneDirty = true;
  }

  public setCameraMode(mode: CameraMode): void {
    if (this.cameraMode !== mode) {
      this.cameraMode = mode;
      this.sceneDirty = true;
    }
  }

  public getCameraMode(): CameraMode {
    return this.cameraMode;
  }

  private getOrCreateSkinTexture(kind: AirframeKind): CanvasTexture | null {
    let tex = this.skinTextureCache.get(kind) ?? null;
    if (!tex) {
      tex = createAirframePanelTexture(kind, this.hardwareAnisotropy);
      if (tex) this.skinTextureCache.set(kind, tex);
    }
    return tex;
  }

  private disposeVehicles(): void {
    if (this.missileInstancedMesh) {
      this.scene.remove(this.missileInstancedMesh);
      disposeObjectTree(this.missileInstancedMesh);
      this.missileInstancedMesh = null;
      this.missileMat = null;
    }
    for (const slot of this.vehicleSlots) {
      this.scene.remove(slot.flameMesh);
      disposeObjectTree(slot.flameMesh);
      this.scene.remove(slot.trail.line);
      disposeObjectTree(slot.trail.line);
    }
    this.vehicleSlots = [];
  }

  public configureScenario(meta: ScenarioRuntimeMeta, preserveIfSame = false): void {
    const targetVehicleCount = Math.min(meta.vehicleKinds.length, MAX_TELEMETRY_VEHICLES);
    const canReuse =
      preserveIfSame &&
      this.currentMeta?.scenarioId === meta.scenarioId &&
      this.fighterRig?.kind === meta.airframeKind &&
      this.vehicleSlots.length === targetVehicleCount;

    this.currentMeta = meta;
    this.sceneDirty = true;
    this.lastRenderedSeq = -1;

    if (canReuse) {
      return;
    }

    if (this.fighterRig) {
      // 剥离缓存蒙皮纹理后再释放机体几何与材质，避免误删共享纹理并确保零泄漏
      if (this.fighterRig.airframeMat.uniforms.uMap) {
        this.fighterRig.airframeMat.uniforms.uMap.value = null;
      }
      this.scene.remove(this.fighterRig.root);
      disposeObjectTree(this.fighterRig.root);
      this.fighterRig = null;
    }
    this.disposeVehicles();

    const cachedSkin = this.getOrCreateSkinTexture(meta.airframeKind);
    this.fighterRig = createFighterRig(
      meta.airframeKind,
      cachedSkin,
      SUN_DIR_WORLD,
      this.fog.color,
      this.fog.density
    );
    this.scene.add(this.fighterRig.root);

    if (targetVehicleCount > 0) {
      const isMr = meta.vehicleKinds[0] === 'mr_glide';
      const missileGeo = createMergedMissileGeometry(isMr);
      const missileMat = createMilitaryAirframeMaterial(
        null,
        SUN_DIR_WORLD,
        this.fog.color,
        this.fog.density
      );
      const inst = new InstancedMesh(missileGeo, missileMat, targetVehicleCount);
      inst.frustumCulled = false;
      inst.instanceMatrix.setUsage(DynamicDrawUsage);
      this.scene.add(inst);
      this.missileInstancedMesh = inst;
      this.missileMat = missileMat;

      // 导弹共享单 DC 体积火焰几何（带 aColorMetal 内核属性，仅燃烧时 visible）
      const mLen = isMr ? 3.5 : 2.85;
      const mRad = isMr ? 0.11 : 0.088;
      const flameLen = 3.2;
      const rawFlameGeo = new CylinderGeometry(mRad * 1.9, mRad * 0.25, flameLen, 10, 6, true);
      const uvAttr = rawFlameGeo.getAttribute('uv');
      for (let k = 0; k < uvAttr.count; k++) {
        uvAttr.setY(k, 1.0 - uvAttr.getY(k));
      }
      rawFlameGeo.rotateX(-Math.PI / 2);
      rawFlameGeo.translate(0, 0, mLen * 0.5 + flameLen * 0.5);
      const sharedFlameGeo = mergeStaticGeometries([{ geometry: rawFlameGeo, color: 0xffffff }], true);

      for (let i = 0; i < targetVehicleCount; i++) {
        const { material: fMat, uniforms: fUni } = createAfterburnerPlumeMaterial();
        const fMesh = new Mesh(sharedFlameGeo, fMat);
        fMesh.visible = false;
        fMesh.renderOrder = 21;
        this.scene.add(fMesh);

        const trail = createAnchoredTrail(
          VEHICLE_TRAIL_POINTS,
          isMr ? 0xedf6ff : 0xfff3d8,
          0.86
        );
        this.scene.add(trail.line);

        this.vehicleSlots.push({
          pos: new Vector3(),
          quat: new Quaternion(),
          flameMesh: fMesh,
          flameUniforms: fUni,
          trail,
          visible: false
        });
      }
    }

    this.smoothCamOffset.set(0, this.chaseDistance * 0.24, this.chaseDistance);
    this.clearTrails();
    // 预热编译尾焰与座舱框着色器，避免首次开加力或切座舱时触发运行期 Shader 编译尖峰
    if (this.renderer && this.fighterRig) {
      const rig = this.fighterRig;
      const prevCockpit = rig.cockpitFrame.visible;
      rig.cockpitFrame.visible = true;
      for (const nz of rig.nozzles) nz.plumeMesh.visible = true;
      this.renderer.compile(this.scene, this.camera);
      rig.cockpitFrame.visible = prevCockpit;
      for (const nz of rig.nozzles) nz.plumeMesh.visible = false;
    }
  }

  public clearTrails(): void {
    resetAnchoredTrail(this.fighterTrail);
    resetAnchoredTrail(this.wingtipTrails[0]);
    resetAnchoredTrail(this.wingtipTrails[1]);
    for (const slot of this.vehicleSlots) {
      resetAnchoredTrail(slot.trail);
    }
    this.sceneDirty = true;
  }

  public resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    const mobileNow = width <= 980 || height <= 520;
    if (mobileNow !== this.isMobileViewport) {
      this.isMobileViewport = mobileNow;
      this.applyQualityProfile();
    }
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize(width, height, false);
    this.sceneDirty = true;
  }

  public syncAndRender(
    frame: Float64Array | null,
    outTargetScreen?: TacticalTargetScreen
  ): boolean {
    if (!this.renderer) return false;
    if (!frame || !this.fighterRig) {
      if (this.sceneDirty) {
        this.renderer.render(this.scene, this.camera);
        this.sceneDirty = false;
        return true;
      }
      return false;
    }

    const seq = frame[TF_SEQ]!;
    if (seq === this.lastRenderedSeq && !this.sceneDirty) {
      return false;
    }
    this.lastRenderedSeq = seq;
    this.sceneDirty = false;
    const isPaused = frame[TF_PAUSED]! > 0.5;

    const fN = frame[TF_F_POS_N]!;
    const fE = frame[TF_F_POS_E]!;
    const fD = frame[TF_F_POS_D]!;
    const vCount = Math.min(Math.round(frame[TF_VEHICLE_COUNT]!), this.vehicleSlots.length);

    let activeVehicleIdx = -1;
    if (this.cameraMode === 'missile') {
      for (let i = vCount - 1; i >= 0; i--) {
        const flags = Math.round(frame[TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE + V_OFF_FLAGS]!);
        if ((flags & V_FLAG_MOUNTED) === 0) {
          activeVehicleIdx = i;
          break;
        }
      }
    }

    let originN = fN;
    let originE = fE;
    let originD = fD;
    if (activeVehicleIdx >= 0) {
      const base = TF_VEHICLES_OFFSET + activeVehicleIdx * VEHICLE_BLOCK_STRIDE;
      originN = frame[base + V_OFF_POS_N]!;
      originE = frame[base + V_OFF_POS_E]!;
      originD = frame[base + V_OFF_POS_D]!;
    }

    const groundY = originD;
    const terrOffX = -(((originE % TERRAIN_TILE_M) + TERRAIN_TILE_M) % TERRAIN_TILE_M);
    const terrOffZ = ((originN % TERRAIN_TILE_M) + TERRAIN_TILE_M) % TERRAIN_TILE_M;
    this.terrain.mesh.position.set(terrOffX, groundY - 0.12, terrOffZ);
    this.terrain.uniforms.uTileOrigin.value.set(originE - terrOffX, 0, -originN - terrOffZ);

    this.runwayGroup.position.set(-originE, groundY, originN);

    const cloudOffX = -(((originE % CLOUD_WRAP_M) + CLOUD_WRAP_M) % CLOUD_WRAP_M) + CLOUD_WRAP_M * 0.5;
    const cloudOffZ = (((originN % CLOUD_WRAP_M) + CLOUD_WRAP_M) % CLOUD_WRAP_M) - CLOUD_WRAP_M * 0.5;
    this.cloudDeck.position.set(cloudOffX, groundY, cloudOffZ);

    // 高度感知大气色彩同步（天空穹顶 / 地形大气透视 / 机身雾化三者严格同色）
    const altKm = Math.max(0, -originD / 1000);
    const skyMix = Math.min(1, altKm / 12);
    this.skyDome.uniforms.uZenithColor.value.copy(this.lowZenith).lerp(this.highZenith, skyMix);
    this.skyDome.uniforms.uMidColor.value.copy(this.lowMid).lerp(this.highMid, skyMix);
    this.skyDome.uniforms.uHorizonColor.value.copy(this.lowHorizon).lerp(this.highHorizon, skyMix);
    this.fog.color.copy(this.lowFog).lerp(this.highFog, skyMix);
    // 显著削减 2000~6000m 中空灰白雾浓度，保留清晰立体的地貌层次与远距空气透视
    this.fog.density = 0.000021 - skyMix * 0.000013;
    (this.scene.background as Color).copy(this.skyDome.uniforms.uMidColor.value);

    this.terrain.uniforms.uHorizonColor.value.copy(this.skyDome.uniforms.uHorizonColor.value);
    this.terrain.uniforms.uFogDensity.value = this.fog.density;

    const rig = this.fighterRig;
    const afUni = rig.airframeMat.uniforms;
    (afUni.uFogColor!.value as Color).copy(this.fog.color);
    afUni.uFogDensity!.value = this.fog.density;
    (afUni.uSkyColor!.value as Color).copy(this.skyDome.uniforms.uMidColor.value).lerp(this.skyDome.uniforms.uHorizonColor.value, 0.35);

    if (this.missileMat) {
      (this.missileMat.uniforms.uFogColor!.value as Color).copy(this.fog.color);
      this.missileMat.uniforms.uFogDensity!.value = this.fog.density;
    }

    nedDeltaToThree(fN - originN, fE - originE, fD - originD, rig.root.position);
    nedQuatToThree(frame[TF_F_Q0]!, frame[TF_F_Q1]!, frame[TF_F_Q2]!, frame[TF_F_Q3]!, rig.root.quaternion);

    // 操纵面联动
    const dE = frame[TF_F_DELTA_E]!;
    const dA = frame[TF_F_DELTA_A]!;
    const dR = frame[TF_F_DELTA_R]!;
    rig.elevators.rotation.x = dE;
    rig.rightAileron.rotation.x = -dA;
    rig.leftAileron.rotation.x = dA;
    for (let i = 0; i < rig.rudders.length; i++) {
      rig.rudders[i]!.rotation.y = -dR;
    }

    // 矢量喷口与单 DC 程序化体积加力尾焰
    const nozzleCount = Math.round(frame[TF_F_NOZZLE_COUNT]!);
    const n0 = frame[TF_F_NOZZLE_0]!;
    const n1 = frame[TF_F_NOZZLE_1]!;
    const n2 = frame[TF_F_NOZZLE_2]!;
    const n3 = frame[TF_F_NOZZLE_3]!;
    const abMask = Math.round(frame[TF_F_AB_MASK]!);
    const throttle = frame[TF_F_THROTTLE]!;
    const spool = frame[TF_F_SPOOL]!;
    const simTime = frame[TF_TIME_SEC]!;
    const flicker = 0.96 + 0.04 * Math.sin(simTime * 54);

    for (let i = 0; i < rig.nozzles.length; i++) {
      const nz = rig.nozzles[i]!;
      if (rig.kind === 'f16' && nozzleCount >= 2) {
        nz.pivot.rotation.set(n0, -n1, 0);
      } else if (rig.kind === 'fa18_harv' && nozzleCount >= 4) {
        const pitch = i === 0 ? n0 : n2;
        const yaw = i === 0 ? n1 : n3;
        nz.pivot.rotation.set(pitch, -yaw, 0);
      } else if (rig.kind === 'su35' && nozzleCount >= 2) {
        const ang = i === 0 ? n0 : n1;
        nz.pivot.rotation.set(ang, 0, 0);
      }

      const isAb = (abMask & (1 << i)) !== 0;
      const flameIntensity = Math.max(0, Math.min(1, spool * 0.65 + throttle * 0.35));
      const visible = flameIntensity > 0.14;
      nz.plumeMesh.visible = visible;
      if (visible) {
        const lenScale = (isAb ? 0.92 + throttle * 0.65 : 0.24 + flameIntensity * 0.38) * flicker;
        const radScale = isAb ? 1.08 : 0.72;
        nz.plumeMesh.scale.set(radScale, radScale, lenScale);
        nz.plumeUniforms.uTime.value = simTime;
        nz.plumeUniforms.uIntensity.value = isAb ? 0.95 : flameIntensity * 0.72;
        nz.plumeUniforms.uAfterburner.value = isAb ? 1.0 : 0.0;
      }
    }

    rig.gearGroup.visible = frame[TF_F_GEAR_DEPLOYED]! > 0.5;
    const isCockpit = this.cameraMode === 'cockpit';
    rig.cockpitFrame.visible = isCockpit;
    rig.canopyMesh.visible = !isCockpit;

    appendAndSyncAnchoredTrail(this.fighterTrail, fN, fE, fD, 18, originN, originE, originD, true);

    if (this.qualityProfile.enableWingtipTrails && this.drsScale >= 0.75) {
      const alphaDeg = Math.abs((frame[TF_F_ALPHA]! * 180) / Math.PI);
      const nzAbs = Math.abs(frame[TF_F_NZ]!);
      const vN = frame[TF_F_VEL_N]!;
      const vE = frame[TF_F_VEL_E]!;
      const vD = frame[TF_F_VEL_D]!;
      const speedSq = vN * vN + vE * vE + vD * vD;
      const emitVortex = speedSq > 1600 && (alphaDeg > 8.5 || nzAbs > 2.1);

      for (let t = 0; t < 2; t++) {
        const tipTrail = this.wingtipTrails[t]!;
        const mat = tipTrail.line.material as LineBasicMaterial;
        if (emitVortex) {
          this.tmpVecA.copy(rig.wingtipAnchors[t]!).applyQuaternion(rig.root.quaternion);
          const tipN = fN - this.tmpVecA.z;
          const tipE = fE + this.tmpVecA.x;
          const tipD = fD - this.tmpVecA.y;
          const strength = Math.min(0.68, 0.25 + (Math.max(alphaDeg - 8.5, (nzAbs - 2.1) * 4) / 22) * 0.43);
          mat.opacity = strength;
          appendAndSyncAnchoredTrail(tipTrail, tipN, tipE, tipD, 8, originN, originE, originD, true);
        } else {
          if (mat.opacity > 0.02) {
            mat.opacity *= 0.92;
            appendAndSyncAnchoredTrail(tipTrail, fN, fE, fD, 8, originN, originE, originD, false);
          } else if (tipTrail.count > 0) {
            resetAnchoredTrail(tipTrail);
          }
        }
      }
    }

    // 全部验证弹 InstancedMesh 合批同步（1 DC）
    if (this.missileInstancedMesh && vCount > 0) {
      for (let i = 0; i < vCount; i++) {
        const slot = this.vehicleSlots[i]!;
        const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
        const flags = Math.round(frame[base + V_OFF_FLAGS]!);
        const mounted = (flags & V_FLAG_MOUNTED) !== 0;
        const burning = (flags & V_FLAG_BURNING) !== 0;

        if (mounted) {
          const anchor = rig.hardpointAnchors[i];
          if (anchor) {
            slot.pos.copy(anchor).applyQuaternion(rig.root.quaternion).add(rig.root.position);
            slot.quat.copy(rig.root.quaternion);
            slot.visible = true;
            this.tmpMat4.compose(slot.pos, slot.quat, this.tmpScaleOne);
          } else {
            slot.visible = false;
            this.tmpMat4.compose(slot.pos, slot.quat, this.tmpScaleZero);
          }
          slot.flameMesh.visible = false;
          if (slot.trail.count > 0) {
            resetAnchoredTrail(slot.trail);
          }
        } else {
          const vN = frame[base + V_OFF_POS_N]!;
          const vE = frame[base + V_OFF_POS_E]!;
          const vD = frame[base + V_OFF_POS_D]!;
          slot.visible = true;
          nedDeltaToThree(vN - originN, vE - originE, vD - originD, slot.pos);
          nedQuatToThree(
            frame[base + V_OFF_Q0]!,
            frame[base + V_OFF_Q1]!,
            frame[base + V_OFF_Q2]!,
            frame[base + V_OFF_Q3]!,
            slot.quat
          );
          this.tmpMat4.compose(slot.pos, slot.quat, this.tmpScaleOne);
          slot.flameMesh.visible = burning;
          if (burning) {
            slot.flameMesh.position.copy(slot.pos);
            slot.flameMesh.quaternion.copy(slot.quat);
            slot.flameMesh.scale.set(1, 1, flicker);
            slot.flameUniforms.uTime.value = simTime;
            slot.flameUniforms.uIntensity.value = 1.0;
            slot.flameUniforms.uAfterburner.value = 0.2;
          }
          appendAndSyncAnchoredTrail(slot.trail, vN, vE, vD, 14, originN, originE, originD, true);
        }
        this.missileInstancedMesh.setMatrixAt(i, this.tmpMat4);
      }
      this.missileInstancedMesh.instanceMatrix.needsUpdate = true;
    }

    const tCount = Math.min(Math.round(frame[TF_TARGET_COUNT]!), MAX_TELEMETRY_TARGETS);
    let hasPrimaryTarget = false;
    for (let i = 0; i < MAX_TELEMETRY_TARGETS; i++) {
      const marker = this.targetMarkers[i]!;
      const base = TF_TARGETS_OFFSET + i * TARGET_BLOCK_STRIDE;
      if (i < tCount && frame[base + T_OFF_ACTIVE]! > 0.5) {
        marker.visible = true;
        nedDeltaToThree(
          frame[base + T_OFF_POS_N]! - originN,
          frame[base + T_OFF_POS_E]! - originE,
          frame[base + T_OFF_POS_D]! - originD,
          marker.position
        );
        if (i === 0) hasPrimaryTarget = true;
        if (!isPaused) {
          marker.rotation.y += 0.025;
        }
      } else {
        marker.visible = false;
      }
    }

    this.updateCamera(frame, rig, activeVehicleIdx);
    this.skyDome.mesh.position.copy(this.camera.position);

    // 零 GC 3D->2D 目标投影桥接，供 HUD 实时绘制 TD Box 与视场外方向箭
    if (outTargetScreen) {
      if (hasPrimaryTarget) {
        this.camera.updateMatrixWorld();
        const tPos = this.targetMarkers[0]!.position;
        this.tmpVecA.copy(tPos).sub(this.camera.position);
        this.camera.getWorldDirection(this.tmpCamForward);
        const inFront = this.tmpVecA.dot(this.tmpCamForward) > 0;

        this.tmpProj.copy(tPos).project(this.camera);
        let ndcX = this.tmpProj.x;
        let ndcY = this.tmpProj.y;
        if (!inFront) {
          ndcX = -ndcX;
          ndcY = -ndcY;
        }
        const sx = (ndcX + 1) * 0.5;
        const sy = (1 - ndcY) * 0.5;
        const onScreen = inFront && sx >= 0.06 && sx <= 0.94 && sy >= 0.08 && sy <= 0.92;

        outTargetScreen.active = true;
        outTargetScreen.inFront = inFront;
        outTargetScreen.onScreen = onScreen;
        outTargetScreen.screenXNorm = Math.max(0.06, Math.min(0.94, sx));
        outTargetScreen.screenYNorm = Math.max(0.1, Math.min(0.9, sy));
        outTargetScreen.edgeAngleRad = Math.atan2(sy - 0.5, sx - 0.5);
      } else {
        outTargetScreen.active = false;
        outTargetScreen.inFront = false;
        outTargetScreen.onScreen = false;
      }
    }

    if (this.timerExt) {
      const gl2 = this.renderer.getContext() as WebGL2RenderingContext;
      this.pollGpuTimerQueries(gl2);
      if (this.pendingGpuQueries.length < 4) {
        const q = gl2.createQuery();
        if (q) {
          gl2.beginQuery(this.timerExt.TIME_ELAPSED_EXT, q);
          this.renderer.render(this.scene, this.camera);
          gl2.endQuery(this.timerExt.TIME_ELAPSED_EXT);
          this.pendingGpuQueries.push(q);
          return true;
        }
      }
    }
    this.renderer.render(this.scene, this.camera);
    return true;
  }

  private updateCamera(frame: Float64Array, rig: FighterRig, activeVehicleIdx: number): void {
    const fPos = rig.root.position;
    const fQuat = rig.root.quaternion;

    if (this.cameraMode === 'cockpit') {
      const scale = rig.kind === 'su35' ? 1.28 : rig.kind === 'fa18_harv' ? 1.1 : 1.0;
      const alphaDeg = (frame[TF_F_ALPHA]! * 180) / Math.PI;
      const nzG = frame[TF_F_NZ]!;
      const buffet = computeCockpitBuffetOffset(alphaDeg, nzG, frame[TF_TIME_SEC]!, this.tmpBuffet);

      this.tmpVecA
        .set(buffet.x, 0.98 * scale + buffet.y, -2.52 * scale)
        .applyQuaternion(fQuat)
        .add(fPos);
      this.tmpVecB
        .set(buffet.x * 2.2, 0.88 * scale + buffet.y * 2.2, -80)
        .applyQuaternion(fQuat)
        .add(fPos);
      this.tmpCamUp.set(0, 1, 0).applyQuaternion(fQuat);
      this.camera.position.copy(this.tmpVecA);
      this.camera.up.copy(this.tmpCamUp);
      this.camera.lookAt(this.tmpVecB);
      return;
    }

    if (this.cameraMode === 'missile' && activeVehicleIdx >= 0) {
      const slot = this.vehicleSlots[activeVehicleIdx]!;
      this.tmpVecA.set(0, 2.2, 8.5).applyQuaternion(slot.quat).add(slot.pos);
      this.camera.position.copy(this.tmpVecA);
      this.camera.up.set(0, 1, 0);
      this.camera.lookAt(slot.pos);
      return;
    }

    if (this.cameraMode === 'orbit') {
      const dist = this.orbitDistance;
      const cosP = Math.cos(this.orbitPitch);
      this.tmpCamPos.set(
        fPos.x + dist * cosP * Math.sin(this.orbitYaw),
        fPos.y + dist * Math.sin(this.orbitPitch),
        fPos.z + dist * cosP * Math.cos(this.orbitYaw)
      );
      this.camera.position.copy(this.tmpCamPos);
      this.camera.up.set(0, 1, 0);
      this.camera.lookAt(fPos);
      return;
    }

    const vN = frame[TF_F_VEL_N]!;
    const vE = frame[TF_F_VEL_E]!;
    const vD = frame[TF_F_VEL_D]!;
    const speed = Math.sqrt(vN * vN + vE * vE + vD * vD);

    if (speed > 20) {
      nedDeltaToThree(vN, vE, vD, this.tmpVecA).normalize();
      this.tmpVecB.copy(this.tmpVecA).multiplyScalar(-this.chaseDistance);
      this.tmpVecB.y += this.chaseDistance * 0.22;
    } else {
      this.tmpVecB.set(0, this.chaseDistance * 0.24, this.chaseDistance).applyQuaternion(fQuat);
    }

    this.smoothCamOffset.lerp(this.tmpVecB, 0.14);
    this.tmpCamPos.copy(fPos).add(this.smoothCamOffset);
    const minCamY = this.terrain.mesh.position.y + 1.4;
    if (this.tmpCamPos.y < minCamY) {
      this.tmpCamPos.y = minCamY;
    }
    this.camera.position.copy(this.tmpCamPos);
    this.camera.up.set(0, 1, 0);
    this.tmpCamTarget.copy(fPos);
    this.tmpCamTarget.y += 0.85;
    this.camera.lookAt(this.tmpCamTarget);
  }

  public getCurrentMeta(): ScenarioRuntimeMeta | null {
    return this.currentMeta;
  }

  public dispose(): void {
    const el = this.renderer?.domElement ?? this.container;
    el.removeEventListener('pointerdown', this.onPointerDownBound);
    window.removeEventListener('pointermove', this.onPointerMoveBound);
    window.removeEventListener('pointerup', this.onPointerUpBound);
    window.removeEventListener('pointercancel', this.onPointerUpBound);
    el.removeEventListener('wheel', this.onWheelBound);

    if (this.fighterRig) {
      if (this.fighterRig.airframeMat.uniforms.uMap) {
        this.fighterRig.airframeMat.uniforms.uMap.value = null;
      }
      this.scene.remove(this.fighterRig.root);
      disposeObjectTree(this.fighterRig.root);
      this.fighterRig = null;
    }
    for (const tex of this.skinTextureCache.values()) {
      tex.dispose();
    }
    this.skinTextureCache.clear();

    this.disposeVehicles();

    for (const m of this.targetMarkers) {
      this.scene.remove(m);
      disposeObjectTree(m);
    }
    this.targetMarkers = [];

    disposeObjectTree(this.skyDome.mesh);
    disposeObjectTree(this.terrain.mesh);
    disposeObjectTree(this.runwayGroup);
    disposeObjectTree(this.cloudDeck);
    disposeObjectTree(this.fighterTrail.line);
    disposeObjectTree(this.wingtipTrails[0].line);
    disposeObjectTree(this.wingtipTrails[1].line);

    if (this.renderer) {
      if (this.pendingGpuQueries.length > 0) {
        const gl2 = this.renderer.getContext() as WebGL2RenderingContext;
        for (const q of this.pendingGpuQueries) {
          gl2.deleteQuery(q);
        }
        this.pendingGpuQueries = [];
      }
      this.renderer.domElement.removeEventListener('webglcontextlost', this.onContextLostBound);
      this.renderer.domElement.removeEventListener('webglcontextrestored', this.onContextRestoredBound);
      this.renderer.dispose();
      if (this.renderer.domElement.parentElement === this.container) {
        this.container.removeChild(this.renderer.domElement);
      }
    }
  }
}
