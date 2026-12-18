import {
  AdditiveBlending,
  BackSide,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  CapsuleGeometry,
  ClampToEdgeWrapping,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DirectionalLight,
  DoubleSide,
  DynamicDrawUsage,
  ExtrudeGeometry,
  FogExp2,
  GridHelper,
  Group,
  HemisphereLight,
  InstancedMesh,
  LessEqualDepth,
  Line,
  LineBasicMaterial,
  LinearMipmapNearestFilter,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  MeshPhongMaterial,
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
  Shape,
  SphereGeometry,
  Texture,
  Vector3,
  WebGLRenderer,
  type ExtrudeGeometryOptions,
  type Material,
  type Object3D
} from 'three';
import type { AirframeKind, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';
import type { TacticalTargetScreen } from '../tactical/MissionDirector.js';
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
  V_OFF_FIN_E,
  V_OFF_FIN_R,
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
  readonly cloudCount: number;
  readonly enableWingtipTrails: boolean;
  readonly terrainGridOpacity: number;
}

export function resolveQualityProfile(
  tier: RenderQualityTier,
  isMobile: boolean
): RenderQualityProfile {
  if (tier === 'eco') {
    return {
      tier: 'eco',
      maxPixelRatio: 1.0,
      cloudCount: 4,
      enableWingtipTrails: false,
      terrainGridOpacity: 0.14
    };
  }
  if (isMobile) {
    return {
      tier: 'standard',
      maxPixelRatio: 1.15,
      cloudCount: 10,
      enableWingtipTrails: true,
      terrainGridOpacity: 0.18
    };
  }
  return {
    tier: 'standard',
    maxPixelRatio: 1.4,
    cloudCount: 18,
    enableWingtipTrails: true,
    terrainGridOpacity: 0.2
  };
}

/**
 * 动态分辨率缩放（DRS）纯计算器：
 * 在低配手机或 4x CPU 节流下自动降低光栅化像素数与云层/拉烟开销，算力恢复后平滑回升。
 */
export function computeAdaptiveRenderScale(
  currentScale: number,
  frameIntervalEmaMs: number,
  minScale = 0.52,
  maxScale = 1.0
): number {
  if (!Number.isFinite(frameIntervalEmaMs) || frameIntervalEmaMs <= 0) {
    return currentScale;
  }
  if (frameIntervalEmaMs > 62) {
    return Math.max(minScale, Number((currentScale - 0.16).toFixed(2)));
  }
  if (frameIntervalEmaMs > 36) {
    return Math.max(minScale, Number((currentScale - 0.08).toFixed(2)));
  }
  if (frameIntervalEmaMs < 21 && currentScale < maxScale) {
    return Math.min(maxScale, Number((currentScale + 0.06).toFixed(2)));
  }
  return currentScale;
}

interface NozzleRig {
  readonly pivot: Group;
  readonly outerFlame: Mesh;
  readonly innerCore: Mesh;
  readonly machRings: Mesh[];
  readonly cantRollRad: number;
}

interface FighterRig {
  readonly root: Group;
  readonly kind: AirframeKind;
  readonly fuselageMat: MeshLambertMaterial;
  readonly leftElevator: Group;
  readonly rightElevator: Group;
  readonly leftAileron: Group;
  readonly rightAileron: Group;
  readonly rudders: Group[];
  readonly nozzles: NozzleRig[];
  readonly gearGroup: Group;
  readonly hardpointAnchors: Vector3[];
  readonly wingtipAnchors: readonly [Vector3, Vector3];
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

interface VehicleRig {
  readonly root: Group;
  readonly flameOuter: Mesh;
  readonly flameCore: Mesh;
  readonly fins: Group[];
  readonly trail: AnchoredTrail;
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

const FIGHTER_TRAIL_POINTS = 200;
const WINGTIP_TRAIL_POINTS = 72;
const VEHICLE_TRAIL_POINTS = 150;
const GRID_TILE_M = 500;
const TERRAIN_TILE_M = 750;
const CLOUD_WRAP_M = 16000;
const MAX_CLOUD_INSTANCES = 18;
const TRAIL_REANCHOR_DIST_M = 16000;
const SUN_DIR_WORLD = new Vector3(0.56, 0.68, 0.47).normalize();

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

function createAirframeSkinTexture(kind: AirframeKind): CanvasTexture | null {
  const pair = makeCanvas(128, 128);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  if (kind === 'f16') {
    const grad = ctx.createLinearGradient(0, 0, 128, 128);
    grad.addColorStop(0, '#6e7c89');
    grad.addColorStop(0.5, '#7e8c99');
    grad.addColorStop(1, '#5e6c78');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    ctx.fillStyle = 'rgba(54, 66, 78, 0.35)';
    ctx.fillRect(0, 0, 128, 36);
    ctx.fillRect(48, 64, 80, 24);
  } else if (kind === 'fa18_harv') {
    ctx.fillStyle = '#cfd8e0';
    ctx.fillRect(0, 0, 128, 128);
    ctx.fillStyle = 'rgba(34, 78, 134, 0.24)';
    ctx.fillRect(0, 54, 128, 18);
    ctx.fillStyle = 'rgba(186, 56, 48, 0.24)';
    ctx.fillRect(0, 72, 128, 5);
  } else {
    ctx.fillStyle = '#62798c';
    ctx.fillRect(0, 0, 128, 128);
    ctx.fillStyle = '#7e97aa';
    ctx.beginPath();
    ctx.moveTo(0, 12);
    ctx.lineTo(59, 0);
    ctx.lineTo(78, 47);
    ctx.lineTo(21, 69);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#475b6d';
    ctx.beginPath();
    ctx.moveTo(66, 56);
    ctx.lineTo(128, 39);
    ctx.lineTo(128, 102);
    ctx.lineTo(56, 116);
    ctx.closePath();
    ctx.fill();
  }

  ctx.strokeStyle = 'rgba(20, 28, 36, 0.34)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let p = 16; p < 128; p += 16) {
    ctx.moveTo(p + 0.5, 0);
    ctx.lineTo(p + 0.5, 128);
    ctx.moveTo(0, p + 0.5);
    ctx.lineTo(128, p + 0.5);
  }
  ctx.stroke();

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.needsUpdate = true;
  return tex;
}

/**
 * 预烘焙日光辐照度的战术地形纹理（配合 MeshBasicMaterial 实现地表零片元光照 ALU）
 */
function createTerrainTexture(): CanvasTexture | null {
  const pair = makeCanvas(256, 256);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  ctx.fillStyle = '#4e5f52';
  ctx.fillRect(0, 0, 256, 256);

  const palette = ['#546657', '#5d6c5a', '#46564d', '#66725e', '#4f605a', '#636857'];
  let seed = 918273;
  for (let i = 0; i < 48; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const x = seed % 256;
    const y = (seed >>> 8) % 256;
    const w = 18 + ((seed >>> 16) % 48);
    const h = 18 + ((seed >>> 21) % 48);
    ctx.fillStyle = palette[i % palette.length]!;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(x, y, w, h);
    if (x + w > 256) ctx.fillRect(x - 256, y, w, h);
    if (y + h > 256) ctx.fillRect(x, y - 256, w, h);
  }

  ctx.globalAlpha = 0.24;
  ctx.strokeStyle = '#8b8976';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const pos = i * 32 + 9;
    ctx.moveTo(0, pos);
    ctx.lineTo(256, pos);
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, 256);
  }
  ctx.stroke();

  ctx.globalAlpha = 1;
  for (let i = 0; i < 900; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const x = seed % 256;
    const y = (seed >>> 9) % 256;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(22,30,24,0.16)' : 'rgba(205,216,196,0.11)';
    ctx.fillRect(x, y, 2, 2);
  }

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.minFilter = LinearMipmapNearestFilter;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.repeat.set(96, 96);
  tex.needsUpdate = true;
  return tex;
}

function createRunwayAsphaltTexture(): CanvasTexture | null {
  const pair = makeCanvas(256, 256);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  const grad = ctx.createLinearGradient(0, 0, 256, 0);
  grad.addColorStop(0, '#505860');
  grad.addColorStop(0.08, '#3b424a');
  grad.addColorStop(0.5, '#343a42');
  grad.addColorStop(0.92, '#3b424a');
  grad.addColorStop(1, '#505860');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);

  ctx.strokeStyle = 'rgba(18, 22, 26, 0.42)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let y = 0; y < 256; y += 16) {
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(256, y + 0.5);
  }
  for (let x = 32; x < 256; x += 32) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, 256);
  }
  ctx.stroke();

  let seed = 314159;
  for (let i = 0; i < 88; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const lane = i % 2 === 0 ? 114 : 142;
    const offset = (seed % 22) - 11;
    const x = lane + offset;
    const y = (seed >>> 8) % 256;
    const h = 12 + ((seed >>> 16) % 36);
    ctx.fillStyle = 'rgba(12, 14, 18, 0.22)';
    ctx.fillRect(x, y, 2, h);
  }

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.minFilter = LinearMipmapNearestFilter;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.repeat.set(1, 24);
  tex.needsUpdate = true;
  return tex;
}

function createCloudPuffTexture(): CanvasTexture | null {
  const pair = makeCanvas(64, 64);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  ctx.clearRect(0, 0, 64, 64);
  const puffs = [
    { x: 32, y: 32, r: 22, a: 0.52 },
    { x: 21, y: 34, r: 17, a: 0.4 },
    { x: 44, y: 33, r: 18, a: 0.42 },
    { x: 29, y: 24, r: 16, a: 0.44 }
  ];
  for (const p of puffs) {
    const g = ctx.createRadialGradient(p.x, p.y, 2, p.x, p.y, p.r);
    g.addColorStop(0, `rgba(242, 247, 252, ${p.a})`);
    g.addColorStop(0.55, `rgba(218, 229, 240, ${(p.a * 0.52).toFixed(3)})`);
    g.addColorStop(1, 'rgba(200, 215, 232, 0)');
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
 * Early-Z 深度后置瑞利天空穹顶（gl_Position = pos.xyww + LessEqualDepth + renderOrder=100）：
 * 仅对未被地表/战机遮挡的天空像素执行片元着色，直接省掉约 45-55% 天空填充开销。
 */
function createSkyDome(): SkyDomeRig {
  const uniforms = {
    uZenithColor: { value: new Color(0x163b6e) },
    uMidColor: { value: new Color(0x4f89c4) },
    uHorizonColor: { value: new Color(0xc7d7e2) },
    uGroundColor: { value: new Color(0x5d6b66) },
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
      varying vec3 vColor;
      void main() {
        vec3 d = normalize(position);
        float h = d.y;
        vec3 col;
        if (h >= 0.0) {
          float lowMix = pow(clamp(h * 2.2, 0.0, 1.0), 0.62);
          float highMix = pow(clamp((h - 0.14) / 0.86, 0.0, 1.0), 0.78);
          col = mix(uHorizonColor, uMidColor, lowMix);
          col = mix(col, uZenithColor, highMix);
          float sunDot = max(dot(d, normalize(uSunDir)), 0.0);
          float s2 = sunDot * sunDot;
          float s4 = s2 * s2;
          float s16 = s4 * s4 * s4 * s4;
          col += vec3(1.0, 0.93, 0.80) * s16 * 0.28;
          col += vec3(1.0, 0.98, 0.90) * (s16 * s16 * s16) * 0.48;
        } else {
          float gMix = pow(clamp(-h * 4.5, 0.0, 1.0), 0.7);
          col = mix(uHorizonColor, uGroundColor, gMix);
        }
        vColor = col;
        vec4 clip = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_Position = clip.xyww;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      void main() {
        gl_FragColor = vec4(vColor, 1.0);
      }
    `
  });

  const mesh = new Mesh(new SphereGeometry(1000, 16, 10), mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 100;
  return { mesh, uniforms };
}

function createCloudDeck(): InstancedMesh {
  const cloudTex = createCloudPuffTexture();
  const geo = new PlaneGeometry(1, 1);
  geo.rotateX(-Math.PI / 2);
  const mat = new MeshBasicMaterial({
    color: 0xeaf1f7,
    map: cloudTex ?? undefined,
    transparent: true,
    opacity: 0.66,
    alphaTest: 0.08,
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
    const size = 480 + ((seed >>> 12) % 480);
    const aspect = 0.68 + ((seed >>> 20) % 52) / 100;

    pos.set(fx * CLOUD_WRAP_M, 1300 + fy * 1100, fz * CLOUD_WRAP_M);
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
          // 每累计 capacity 次推进才整体左移压缩一次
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
          // O(1) 滑动窗口：只写入并上传 1 个新顶点（12 字节）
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

// ==================== 三机型轻量化军工模型（Lambert 哑光漆面 + Phong 镀膜座舱/金属喷口） ====================

function createFighterRig(kind: AirframeKind, cachedSkinTex: CanvasTexture | null): FighterRig {
  const root = new Group();

  const fuselageColor =
    kind === 'f16' ? 0xb4bfc9 : kind === 'fa18_harv' ? 0xe5ebf1 : 0xa9bccb;
  const radomeColor =
    kind === 'f16' ? 0x3a434c : kind === 'fa18_harv' ? 0x2c3846 : 0x343f49;
  const trimColor =
    kind === 'fa18_harv' ? 0x1d4f8a : kind === 'su35' ? 0x4b6276 : 0x4f5c69;
  const stripeColor =
    kind === 'fa18_harv' ? 0xc23c34 : kind === 'su35' ? 0x7c97ac : 0x62707e;

  const fuselageMat = new MeshLambertMaterial({
    color: fuselageColor,
    map: cachedSkinTex ?? undefined
  });
  const radomeMat = new MeshLambertMaterial({ color: radomeColor });
  const trimMat = new MeshLambertMaterial({ color: trimColor });
  const stripeMat = new MeshLambertMaterial({ color: stripeColor });
  const canopyMat =
    kind === 'f16'
      ? new MeshPhongMaterial({
          color: 0x866c2b,
          emissive: 0x1d1607,
          specular: 0xffe49e,
          shininess: 110,
          transparent: true,
          opacity: 0.9
        })
      : new MeshPhongMaterial({
          color: 0x1a2d3d,
          emissive: 0x07131e,
          specular: 0x9bd6ff,
          shininess: 96,
          transparent: true,
          opacity: 0.88
        });
  const nozzleMetalMat = new MeshPhongMaterial({
    color: 0x303740,
    specular: 0x8aa0b4,
    shininess: 72
  });
  const nozzleInnerMat = new MeshBasicMaterial({
    color: 0x442212,
    side: DoubleSide
  });
  const intakeDarkMat = new MeshBasicMaterial({ color: 0x13171d });
  const controlSurfMat = new MeshLambertMaterial({
    color: kind === 'fa18_harv' ? 0xd2dce5 : 0x7d8c9a
  });

  const scale = kind === 'su35' ? 1.32 : kind === 'fa18_harv' ? 1.12 : 1.0;

  const bodyGeo = new CylinderGeometry(0.56 * scale, 0.72 * scale, 9.2 * scale, 12);
  bodyGeo.rotateX(Math.PI / 2);
  const bodyMesh = new Mesh(bodyGeo, fuselageMat);
  bodyMesh.position.set(0, 0, 0.3 * scale);
  root.add(bodyMesh);

  const spineGeo = new BoxGeometry(0.42 * scale, 0.36 * scale, 5.4 * scale);
  const spineMesh = new Mesh(spineGeo, trimMat);
  spineMesh.position.set(0, 0.48 * scale, 1.35 * scale);
  root.add(spineMesh);

  const noseGeo = new ConeGeometry(0.56 * scale, 3.65 * scale, 12);
  noseGeo.rotateX(-Math.PI / 2);
  const noseMesh = new Mesh(noseGeo, radomeMat);
  noseMesh.position.set(0, -0.03 * scale, -6.12 * scale);
  root.add(noseMesh);

  const pitotGeo = new CylinderGeometry(0.02 * scale, 0.035 * scale, 0.9 * scale, 5);
  pitotGeo.rotateX(Math.PI / 2);
  const pitotMesh = new Mesh(pitotGeo, nozzleMetalMat);
  pitotMesh.position.set(0, -0.03 * scale, -8.35 * scale);
  root.add(pitotMesh);

  const canopyGeo = new CapsuleGeometry(0.42 * scale, 1.95 * scale, 5, 10);
  canopyGeo.rotateX(Math.PI / 2);
  const canopy = new Mesh(canopyGeo, canopyMat);
  canopy.position.set(0, 0.54 * scale, -2.48 * scale);
  root.add(canopy);

  const canopyFrameGeo = new BoxGeometry(0.86 * scale, 0.14 * scale, 2.55 * scale);
  const canopyFrame = new Mesh(canopyFrameGeo, radomeMat);
  canopyFrame.position.set(0, 0.36 * scale, -2.45 * scale);
  root.add(canopyFrame);

  const intakeGeo = new BoxGeometry(1.12 * scale, 0.52 * scale, 2.5 * scale);
  const intake = new Mesh(intakeGeo, trimMat);
  intake.position.set(0, -0.56 * scale, -1.55 * scale);
  root.add(intake);

  const intakeHoleGeo = new BoxGeometry(0.94 * scale, 0.38 * scale, 0.15 * scale);
  const intakeHole = new Mesh(intakeHoleGeo, intakeDarkMat);
  intakeHole.position.set(0, -0.56 * scale, -2.76 * scale);
  root.add(intakeHole);

  const wingSpan = kind === 'su35' ? 14.7 : kind === 'fa18_harv' ? 11.4 : 9.2;
  const halfSpan = wingSpan * 0.5;
  const wingShape = new Shape();
  wingShape.moveTo(0.55 * scale, -2.1 * scale);
  wingShape.lineTo(halfSpan, 1.2 * scale);
  wingShape.lineTo(halfSpan, 2.15 * scale);
  wingShape.lineTo(0.55 * scale, 2.35 * scale);
  wingShape.closePath();

  const extrudeOpts: ExtrudeGeometryOptions = { depth: 0.14 * scale, bevelEnabled: false };
  const rightWingGeo = new ExtrudeGeometry(wingShape, extrudeOpts);
  rightWingGeo.rotateX(Math.PI / 2);
  const rightWing = new Mesh(rightWingGeo, fuselageMat);
  rightWing.position.set(0, 0.04 * scale, 0);
  root.add(rightWing);

  const leftWing = rightWing.clone();
  leftWing.scale.x = -1;
  root.add(leftWing);

  const railGeo = new BoxGeometry(0.11 * scale, 0.08 * scale, 1.85 * scale);
  for (const side of [-1, 1]) {
    const rail = new Mesh(railGeo, radomeMat);
    rail.position.set(side * (halfSpan + 0.05 * scale), 0.0, 1.55 * scale);
    root.add(rail);
  }

  const lerxGeo = new BoxGeometry(1.92 * scale, 0.08 * scale, 3.1 * scale);
  const lerx = new Mesh(lerxGeo, stripeMat);
  lerx.position.set(0, 0.08 * scale, -2.28 * scale);
  root.add(lerx);

  const ailWidth = halfSpan * 0.42;
  const ailGeo = new BoxGeometry(ailWidth, 0.09 * scale, 0.52 * scale);
  ailGeo.translate(0, 0, 0.26 * scale);

  const rightAileron = new Group();
  rightAileron.position.set(halfSpan * 0.62, 0.0, 2.05 * scale);
  rightAileron.add(new Mesh(ailGeo, controlSurfMat));
  root.add(rightAileron);

  const leftAileron = new Group();
  leftAileron.position.set(-halfSpan * 0.62, 0.0, 2.05 * scale);
  leftAileron.add(new Mesh(ailGeo, controlSurfMat));
  root.add(leftAileron);

  const tailSpan = 2.4 * scale;
  const tailGeo = new BoxGeometry(tailSpan, 0.1 * scale, 1.35 * scale);
  tailGeo.translate(tailSpan * 0.5, 0, 0.35 * scale);

  const rightElevator = new Group();
  rightElevator.position.set(0.65 * scale, -0.06 * scale, 4.1 * scale);
  rightElevator.add(new Mesh(tailGeo, controlSurfMat));
  root.add(rightElevator);

  const leftTailGeo = new BoxGeometry(tailSpan, 0.1 * scale, 1.35 * scale);
  leftTailGeo.translate(-tailSpan * 0.5, 0, 0.35 * scale);
  const leftElevator = new Group();
  leftElevator.position.set(-0.65 * scale, -0.06 * scale, 4.1 * scale);
  leftElevator.add(new Mesh(leftTailGeo, controlSurfMat));
  root.add(leftElevator);

  const rudders: Group[] = [];
  const finPositions =
    kind === 'f16'
      ? [{ x: 0, tiltZ: 0 }]
      : kind === 'fa18_harv'
        ? [
            { x: -1.05 * scale, tiltZ: 0.34 },
            { x: 1.05 * scale, tiltZ: -0.34 }
          ]
        : [
            { x: -1.45 * scale, tiltZ: 0.08 },
            { x: 1.45 * scale, tiltZ: -0.08 }
          ];

  const finGeo = new BoxGeometry(0.11 * scale, 2.38 * scale, 1.68 * scale);
  const finTipGeo = new BoxGeometry(0.12 * scale, 0.24 * scale, 1.45 * scale);
  const rudderGeo = new BoxGeometry(0.09 * scale, 2.1 * scale, 0.55 * scale);
  rudderGeo.translate(0, 0, 0.275 * scale);

  for (const fp of finPositions) {
    const finGroup = new Group();
    finGroup.position.set(fp.x, 0.35 * scale, 3.8 * scale);
    finGroup.rotation.z = fp.tiltZ;

    const finMesh = new Mesh(finGeo, trimMat);
    finMesh.position.set(0, 1.15 * scale, 0);
    finGroup.add(finMesh);

    const finTip = new Mesh(finTipGeo, stripeMat);
    finTip.position.set(0, 2.24 * scale, 0.08 * scale);
    finGroup.add(finTip);

    const rudderPivot = new Group();
    rudderPivot.position.set(0, 1.15 * scale, 0.82 * scale);
    rudderPivot.add(new Mesh(rudderGeo, controlSurfMat));
    finGroup.add(rudderPivot);
    rudders.push(rudderPivot);

    root.add(finGroup);
  }

  const nozzles: NozzleRig[] = [];
  const nozzleDefs =
    kind === 'f16'
      ? [{ x: 0, y: -0.04, z: 4.9 * scale, cantRoll: 0 }]
      : kind === 'fa18_harv'
        ? [
            { x: -0.68, y: -0.05, z: 5.1 * scale, cantRoll: 0 },
            { x: 0.68, y: -0.05, z: 5.1 * scale, cantRoll: 0 }
          ]
        : [
            { x: -1.15, y: -0.08, z: 5.6 * scale, cantRoll: (32 * Math.PI) / 180 },
            { x: 1.15, y: -0.08, z: 5.6 * scale, cantRoll: (-32 * Math.PI) / 180 }
          ];

  const nozzleGeo = new CylinderGeometry(0.42 * scale, 0.56 * scale, 1.15 * scale, 12, 1, false);
  nozzleGeo.rotateX(Math.PI / 2);
  nozzleGeo.translate(0, 0, 0.52 * scale);
  const innerCupGeo = new CylinderGeometry(0.36 * scale, 0.36 * scale, 0.25 * scale, 10, 1, true);
  innerCupGeo.rotateX(Math.PI / 2);
  innerCupGeo.translate(0, 0, 0.96 * scale);

  const outerFlameGeo = new ConeGeometry(0.38 * scale, 3.8 * scale, 10, 1, true);
  outerFlameGeo.rotateX(Math.PI / 2);
  outerFlameGeo.translate(0, 0, 2.85 * scale);

  const innerCoreGeo = new ConeGeometry(0.22 * scale, 2.4 * scale, 8, 1, true);
  innerCoreGeo.rotateX(Math.PI / 2);
  innerCoreGeo.translate(0, 0, 2.15 * scale);

  const machRingGeo = new ConeGeometry(0.24 * scale, 0.52 * scale, 8, 1, true);
  machRingGeo.rotateX(Math.PI / 2);

  const paddleGeo = kind === 'fa18_harv' ? new BoxGeometry(0.32, 0.08, 0.58) : null;

  for (const nd of nozzleDefs) {
    const mount = new Group();
    mount.position.set(nd.x, nd.y, nd.z);
    mount.rotation.z = nd.cantRoll;
    root.add(mount);

    const pivot = new Group();
    mount.add(pivot);

    pivot.add(new Mesh(nozzleGeo, nozzleMetalMat));
    pivot.add(new Mesh(innerCupGeo, nozzleInnerMat));

    if (paddleGeo) {
      for (let p = 0; p < 3; p++) {
        const ang = (p * 2 * Math.PI) / 3;
        const paddle = new Mesh(paddleGeo, stripeMat);
        paddle.position.set(Math.sin(ang) * 0.56, Math.cos(ang) * 0.56, 1.05 * scale);
        paddle.rotation.z = -ang;
        pivot.add(paddle);
      }
    }

    const outerFlame = new Mesh(
      outerFlameGeo,
      new MeshBasicMaterial({
        color: 0xff8a2b,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
        blending: AdditiveBlending,
        side: DoubleSide
      })
    );
    pivot.add(outerFlame);

    const innerCore = new Mesh(
      innerCoreGeo,
      new MeshBasicMaterial({
        color: 0xfff3d4,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
        blending: AdditiveBlending,
        side: DoubleSide
      })
    );
    pivot.add(innerCore);

    const machRings: Mesh[] = [];
    for (let r = 0; r < 3; r++) {
      const ring = new Mesh(
        machRingGeo,
        new MeshBasicMaterial({
          color: r === 0 ? 0xf5fbff : 0x8fd2ff,
          transparent: true,
          opacity: 0.85 - r * 0.18,
          depthWrite: false,
          blending: AdditiveBlending,
          side: DoubleSide
        })
      );
      ring.position.set(0, 0, (1.65 + r * 0.95) * scale);
      ring.visible = false;
      pivot.add(ring);
      machRings.push(ring);
    }

    nozzles.push({ pivot, outerFlame, innerCore, machRings, cantRollRad: nd.cantRoll });
  }

  const gearGroup = new Group();
  const strutMat = new MeshLambertMaterial({ color: 0xb8c3ce });
  const tireMat = new MeshLambertMaterial({ color: 0x181b20 });
  const legLen = 1.55 * scale;
  const legGeo = new CylinderGeometry(0.08, 0.08, legLen, 6);
  const wheelGeo = new CylinderGeometry(0.28, 0.28, 0.2, 8);
  wheelGeo.rotateZ(Math.PI / 2);

  const strutDefs = [
    { x: 0, z: -3.6 * scale },
    { x: -1.25 * scale, z: 0.65 * scale },
    { x: 1.25 * scale, z: 0.65 * scale }
  ];
  for (const s of strutDefs) {
    const leg = new Mesh(legGeo, strutMat);
    leg.position.set(s.x, -0.45 * scale - legLen * 0.5, s.z);
    gearGroup.add(leg);

    const wheel = new Mesh(wheelGeo, tireMat);
    wheel.position.set(s.x, -0.45 * scale - legLen, s.z);
    gearGroup.add(wheel);
  }
  root.add(gearGroup);

  const hardpointAnchors =
    kind === 'f16'
      ? [new Vector3(-4.57, -0.05, 0.6), new Vector3(4.57, -0.05, 0.6)]
      : kind === 'su35'
        ? [new Vector3(-4.8, -0.35, 0.8), new Vector3(4.8, -0.35, 0.8)]
        : [];

  const wingtipAnchors: readonly [Vector3, Vector3] = [
    new Vector3(-halfSpan, 0.04 * scale, 1.85 * scale),
    new Vector3(halfSpan, 0.04 * scale, 1.85 * scale)
  ];

  return {
    root,
    kind,
    fuselageMat,
    leftElevator,
    rightElevator,
    leftAileron,
    rightAileron,
    rudders,
    nozzles,
    gearGroup,
    hardpointAnchors,
    wingtipAnchors
  };
}

function createVehicleRig(scene: Scene, isMrGlide: boolean): VehicleRig {
  const root = new Group();
  const len = isMrGlide ? 3.5 : 2.85;
  const rad = isMrGlide ? 0.11 : 0.085;

  const bodyMat = new MeshLambertMaterial({ color: 0xdce4ec });
  const noseMat = new MeshLambertMaterial({ color: isMrGlide ? 0x2d3945 : 0xc97b1c });
  const finMat = new MeshLambertMaterial({ color: 0x323b45 });

  const cyl = new CylinderGeometry(rad, rad, len, 8);
  cyl.rotateX(Math.PI / 2);
  root.add(new Mesh(cyl, bodyMat));

  const nose = new ConeGeometry(rad, 0.55, 8);
  nose.rotateX(-Math.PI / 2);
  const noseMesh = new Mesh(nose, noseMat);
  noseMesh.position.set(0, 0, -len * 0.5 - 0.27);
  root.add(noseMesh);

  const fins: Group[] = [];
  const finGeo = new BoxGeometry(0.03, 0.34, 0.36);
  for (let i = 0; i < 4; i++) {
    const finHolder = new Group();
    finHolder.position.set(0, 0, len * 0.44);
    finHolder.rotation.z = (i * Math.PI) / 2 + Math.PI / 4;
    const mesh = new Mesh(finGeo, finMat);
    mesh.position.set(0, 0.2, 0);
    finHolder.add(mesh);
    root.add(finHolder);
    fins.push(finHolder);
  }

  const outerGeo = new ConeGeometry(rad * 2.1, 3.1, 8, 1, true);
  outerGeo.rotateX(Math.PI / 2);
  outerGeo.translate(0, 0, len * 0.5 + 1.55);
  const flameOuter = new Mesh(
    outerGeo,
    new MeshBasicMaterial({
      color: 0xffa638,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      blending: AdditiveBlending,
      side: DoubleSide
    })
  );
  flameOuter.visible = false;
  root.add(flameOuter);

  const coreGeo = new ConeGeometry(rad * 1.15, 1.9, 6, 1, true);
  coreGeo.rotateX(Math.PI / 2);
  coreGeo.translate(0, 0, len * 0.5 + 1.0);
  const flameCore = new Mesh(
    coreGeo,
    new MeshBasicMaterial({
      color: 0xfff8e6,
      transparent: true,
      opacity: 0.95,
      depthWrite: false,
      blending: AdditiveBlending,
      side: DoubleSide
    })
  );
  flameCore.visible = false;
  root.add(flameCore);

  scene.add(root);

  const trail = createAnchoredTrail(
    VEHICLE_TRAIL_POINTS,
    isMrGlide ? 0xedf6ff : 0xfff3d8,
    0.88
  );
  scene.add(trail.line);

  return { root, flameOuter, flameCore, fins, trail };
}

function createRunwayGroup(): Group {
  const group = new Group();
  const runwayLen = 3200;
  const runwayWidth = 54;
  const asphaltTex = createRunwayAsphaltTexture();
  const asphaltGeo = new PlaneGeometry(runwayWidth, runwayLen);
  asphaltGeo.rotateX(-Math.PI / 2);
  const asphaltMat = new MeshBasicMaterial({
    color: 0xd0d8e0,
    map: asphaltTex ?? undefined,
    fog: true
  });
  const asphalt = new Mesh(asphaltGeo, asphaltMat);
  asphalt.position.set(0, 0.04, -runwayLen * 0.45);
  group.add(asphalt);

  const markMat = new MeshBasicMaterial({ color: 0xd8dfe6 });
  const unitPlane = new PlaneGeometry(1, 1);
  unitPlane.rotateX(-Math.PI / 2);

  const dashPositions: number[] = [];
  for (let z = 110; z >= -runwayLen * 0.9; z -= 68) {
    dashPositions.push(z);
  }
  const totalMarks = dashPositions.length + 2 + 8 + 4;
  const marksMesh = new InstancedMesh(unitPlane, markMat, totalMarks);
  const m = new Matrix4();
  const pos = new Vector3();
  const quat = new Quaternion();
  const scl = new Vector3();

  let idx = 0;
  for (let i = 0; i < dashPositions.length; i++) {
    pos.set(0, 0.08, dashPositions[i]!);
    scl.set(1.3, 1, 32);
    m.compose(pos, quat, scl);
    marksMesh.setMatrixAt(idx++, m);
  }
  for (const side of [-1, 1]) {
    pos.set(side * (runwayWidth * 0.46), 0.08, -runwayLen * 0.45);
    scl.set(0.85, 1, runwayLen);
    m.compose(pos, quat, scl);
    marksMesh.setMatrixAt(idx++, m);
  }
  for (let i = -4; i <= 4; i++) {
    if (i === 0) continue;
    pos.set(i * 4.5, 0.09, 130);
    scl.set(2.1, 1, 24);
    m.compose(pos, quat, scl);
    marksMesh.setMatrixAt(idx++, m);
  }
  for (const zTarget of [-260, -480]) {
    for (const side of [-1, 1]) {
      pos.set(side * 11, 0.09, zTarget);
      scl.set(5.4, 1, 36);
      m.compose(pos, quat, scl);
      marksMesh.setMatrixAt(idx++, m);
    }
  }
  marksMesh.instanceMatrix.needsUpdate = true;
  marksMesh.frustumCulled = false;
  group.add(marksMesh);

  const lampCount = 42;
  const lampGeo = new BoxGeometry(0.65, 0.45, 0.65);
  const lampMat = new MeshBasicMaterial({ color: 0xffe4a3 });
  const lamps = new InstancedMesh(lampGeo, lampMat, lampCount);
  let lIdx = 0;
  for (let i = 0; i < lampCount / 2; i++) {
    const z = 140 - i * 155;
    for (const side of [-1, 1]) {
      pos.set(side * (runwayWidth * 0.54), 0.25, z);
      scl.set(1, 1, 1);
      m.compose(pos, quat, scl);
      lamps.setMatrixAt(lIdx++, m);
    }
  }
  lamps.instanceMatrix.needsUpdate = true;
  lamps.frustumCulled = false;
  group.add(lamps);

  const bldgGeo = new BoxGeometry(1, 1, 1);
  const bldgMat = new MeshLambertMaterial({ color: 0x626c76 });
  const bldgDefs = [
    { x: 96, y: 7, z: -120, sx: 34, sy: 14, sz: 44 },
    { x: 96, y: 7, z: -210, sx: 34, sy: 14, sz: 44 },
    { x: 96, y: 7, z: -300, sx: 34, sy: 14, sz: 44 },
    { x: 82, y: 15, z: -430, sx: 14, sy: 30, sz: 14 },
    { x: -110, y: 6, z: -560, sx: 40, sy: 12, sz: 32 },
    { x: 105, y: 6, z: -920, sx: 46, sy: 12, sz: 36 }
  ];
  const bldgs = new InstancedMesh(bldgGeo, bldgMat, bldgDefs.length);
  for (let i = 0; i < bldgDefs.length; i++) {
    const b = bldgDefs[i]!;
    pos.set(b.x, b.y, b.z);
    scl.set(b.sx, b.sy, b.sz);
    m.compose(pos, quat, scl);
    bldgs.setMatrixAt(i, m);
  }
  bldgs.instanceMatrix.needsUpdate = true;
  bldgs.frustumCulled = false;
  group.add(bldgs);

  return group;
}

function createTargetMarker(): Group {
  const g = new Group();
  const body = new Mesh(
    new OctahedronGeometry(10, 0),
    new MeshLambertMaterial({
      color: 0xe84855,
      emissive: 0x6b101d
    })
  );
  g.add(body);

  const ring = new Mesh(
    new RingGeometry(15, 18.5, 16),
    new MeshBasicMaterial({ color: 0xff6b7a, side: DoubleSide })
  );
  ring.rotation.x = Math.PI / 2;
  g.add(ring);
  return g;
}

/**
 * 高性能浮动原点 Three.js DCS 战术 3D 视景同步层：
 * - Early-Z 后置天空穹顶（零被遮挡像素着色）+ 预烘焙光照地表/跑道 + Lambert/Phong 轻量着色；
 * - O(1) 滑动窗口局部上传航迹 + 动态分辨率缩放（DRS）+ 同 seq 零冗余重绘跳过；
 * - 内置 3D->2D 目标投影桥接，零 GC 向平显 HUD 输出精确 TD Box 与离轴指示。
 */
export class FlightScene {
  private readonly container: HTMLElement;
  private readonly renderer: WebGLRenderer | null;
  private readonly scene: Scene;
  private readonly camera: PerspectiveCamera;
  private readonly fog: FogExp2;

  private readonly skyDome: SkyDomeRig;
  private readonly groundPlane: Mesh;
  private readonly gridHelper: GridHelper;
  private readonly runwayGroup: Group;
  private readonly cloudDeck: InstancedMesh;

  private readonly skinTextureCache = new Map<AirframeKind, CanvasTexture>();

  private fighterRig: FighterRig | null = null;
  private vehicleRigs: VehicleRig[] = [];
  private targetMarkers: Group[] = [];
  private currentMeta: ScenarioRuntimeMeta | null = null;

  private readonly fighterTrail: AnchoredTrail;
  private readonly wingtipTrails: readonly [AnchoredTrail, AnchoredTrail];

  private qualityTier: RenderQualityTier = 'standard';
  private isMobileViewport = false;
  private qualityProfile: RenderQualityProfile;
  private drsScale = 1.0;
  private appliedPixelRatio = 1.0;
  private lastDrsAdjustMs = 0;

  private cameraMode: CameraMode = 'chase';
  private orbitYaw = 0.48;
  private orbitPitch = 0.24;
  private orbitDistance = 26;
  private chaseDistance = 22;
  private pointerDown = false;
  private lastPointerX = 0;
  private lastPointerY = 0;

  private lastRenderedSeq = -1;
  private sceneDirty = true;

  // 预分配热路径临时对象（零 GC）
  private readonly tmpVecA = new Vector3();
  private readonly tmpVecB = new Vector3();
  private readonly tmpCamPos = new Vector3();
  private readonly tmpCamTarget = new Vector3();
  private readonly tmpCamUp = new Vector3(0, 1, 0);
  private readonly tmpProj = new Vector3();
  private readonly tmpCamForward = new Vector3();
  private readonly smoothCamOffset = new Vector3(0, 5.5, 22);
  private readonly lowZenith = new Color(0x1b4b86);
  private readonly highZenith = new Color(0x06152c);
  private readonly lowMid = new Color(0x5a94cd);
  private readonly highMid = new Color(0x1b477e);
  private readonly lowHorizon = new Color(0xcbd9e2);
  private readonly highHorizon = new Color(0x6d99c2);
  private readonly lowFog = new Color(0xb5c7d4);
  private readonly highFog = new Color(0x4b76a3);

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
        antialias: false,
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
          antialias: false,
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
      }
    } catch {
      renderer = null;
    }
    this.renderer = renderer;

    this.scene = new Scene();
    this.scene.background = new Color(0x5288be);
    this.fog = new FogExp2(0xb5c7d4, 0.000044);
    this.scene.fog = this.fog;

    this.camera = new PerspectiveCamera(
      56,
      (container.clientWidth || 1280) / Math.max(1, container.clientHeight || 720),
      0.3,
      56000
    );

    const hemi = new HemisphereLight(0xa3cef5, 0x5c594f, 1.15);
    this.scene.add(hemi);

    const sun = new DirectionalLight(0xfff4e0, 2.25);
    sun.position.copy(SUN_DIR_WORLD).multiplyScalar(420);
    this.scene.add(sun);

    this.skyDome = createSkyDome();
    this.scene.add(this.skyDome.mesh);

    const groundTex = createTerrainTexture();
    const groundGeo = new PlaneGeometry(68000, 68000);
    groundGeo.rotateX(-Math.PI / 2);
    const groundMat = new MeshBasicMaterial({
      color: 0xd0dad0,
      map: groundTex ?? undefined,
      fog: true
    });
    this.groundPlane = new Mesh(groundGeo, groundMat);
    this.scene.add(this.groundPlane);

    this.gridHelper = new GridHelper(18000, 36, 0x6f8b80, 0x4b625a);
    const gridMat = this.gridHelper.material as Material;
    gridMat.transparent = true;
    gridMat.opacity = this.qualityProfile.terrainGridOpacity;
    this.scene.add(this.gridHelper);

    this.runwayGroup = createRunwayGroup();
    this.scene.add(this.runwayGroup);

    this.cloudDeck = createCloudDeck();
    this.cloudDeck.count = this.qualityProfile.cloudCount;
    this.scene.add(this.cloudDeck);

    this.fighterTrail = createAnchoredTrail(FIGHTER_TRAIL_POINTS, 0xdbeeff, 0.52);
    this.scene.add(this.fighterTrail.line);

    const leftTipTrail = createAnchoredTrail(WINGTIP_TRAIL_POINTS, 0xf2f7fc, 0.48);
    const rightTipTrail = createAnchoredTrail(WINGTIP_TRAIL_POINTS, 0xf2f7fc, 0.48);
    this.wingtipTrails = [leftTipTrail, rightTipTrail];
    this.scene.add(leftTipTrail.line);
    this.scene.add(rightTipTrail.line);

    for (let i = 0; i < MAX_TELEMETRY_TARGETS; i++) {
      const m = createTargetMarker();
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

  /** 根据主线程实测帧间隔 EMA 自动调节 DRS 像素倍率与低开销云层预算 */
  public updateAdaptivePerformance(frameIntervalEmaMs: number, nowMs: number): void {
    if (nowMs - this.lastDrsAdjustMs < 550) return;
    const nextScale = computeAdaptiveRenderScale(this.drsScale, frameIntervalEmaMs, 0.52, 1.0);
    if (Math.abs(nextScale - this.drsScale) < 0.04) return;
    this.lastDrsAdjustMs = nowMs;
    this.drsScale = nextScale;
    this.applyEffectivePixelRatio();
    // 高负载下自动收缩云层与翼尖拉烟以保障流畅度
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
    const targetRatio = Math.max(0.5, Number((baseRatio * this.drsScale).toFixed(2)));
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
    const gridMat = this.gridHelper.material as Material;
    gridMat.opacity = this.qualityProfile.terrainGridOpacity;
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
      tex = createAirframeSkinTexture(kind);
      if (tex) this.skinTextureCache.set(kind, tex);
    }
    return tex;
  }

  public configureScenario(meta: ScenarioRuntimeMeta, preserveIfSame = false): void {
    const canReuse =
      preserveIfSame &&
      this.currentMeta?.scenarioId === meta.scenarioId &&
      this.fighterRig?.kind === meta.airframeKind &&
      this.vehicleRigs.length === Math.min(meta.vehicleKinds.length, MAX_TELEMETRY_VEHICLES);

    this.currentMeta = meta;
    this.sceneDirty = true;
    this.lastRenderedSeq = -1;

    if (canReuse) {
      return;
    }

    if (this.fighterRig) {
      // 剥离缓存复用蒙皮纹理后再释放机体几何与材质，避免重复绘制且零显存泄漏
      this.fighterRig.fuselageMat.map = null;
      this.scene.remove(this.fighterRig.root);
      disposeObjectTree(this.fighterRig.root);
      this.fighterRig = null;
    }
    for (const vr of this.vehicleRigs) {
      this.scene.remove(vr.root);
      disposeObjectTree(vr.root);
      this.scene.remove(vr.trail.line);
      disposeObjectTree(vr.trail.line);
    }
    this.vehicleRigs = [];

    const cachedSkin = this.getOrCreateSkinTexture(meta.airframeKind);
    this.fighterRig = createFighterRig(meta.airframeKind, cachedSkin);
    this.scene.add(this.fighterRig.root);

    for (let i = 0; i < Math.min(meta.vehicleKinds.length, MAX_TELEMETRY_VEHICLES); i++) {
      const isMr = meta.vehicleKinds[i] === 'mr_glide';
      this.vehicleRigs.push(createVehicleRig(this.scene, isMr));
    }

    this.smoothCamOffset.set(0, this.chaseDistance * 0.25, this.chaseDistance);
    this.clearTrails();
    this.renderer?.compile(this.scene, this.camera);
  }

  public clearTrails(): void {
    resetAnchoredTrail(this.fighterTrail);
    resetAnchoredTrail(this.wingtipTrails[0]);
    resetAnchoredTrail(this.wingtipTrails[1]);
    for (const vr of this.vehicleRigs) {
      resetAnchoredTrail(vr.trail);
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
    // 零冗余帧跳过：同 seq 且未主动改视角/缩放时直接跳过 WebGL 重复渲染
    if (seq === this.lastRenderedSeq && !this.sceneDirty) {
      return false;
    }
    this.lastRenderedSeq = seq;
    this.sceneDirty = false;
    const isPaused = frame[TF_PAUSED]! > 0.5;

    const fN = frame[TF_F_POS_N]!;
    const fE = frame[TF_F_POS_E]!;
    const fD = frame[TF_F_POS_D]!;
    const vCount = Math.min(Math.round(frame[TF_VEHICLE_COUNT]!), this.vehicleRigs.length);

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
    this.groundPlane.position.set(terrOffX, groundY - 0.12, terrOffZ);

    const gridOffX = -(((originE % GRID_TILE_M) + GRID_TILE_M) % GRID_TILE_M);
    const gridOffZ = ((originN % GRID_TILE_M) + GRID_TILE_M) % GRID_TILE_M;
    this.gridHelper.position.set(gridOffX, groundY + 0.02, gridOffZ);
    this.runwayGroup.position.set(-originE, groundY, originN);

    const cloudOffX = -(((originE % CLOUD_WRAP_M) + CLOUD_WRAP_M) % CLOUD_WRAP_M) + CLOUD_WRAP_M * 0.5;
    const cloudOffZ = (((originN % CLOUD_WRAP_M) + CLOUD_WRAP_M) % CLOUD_WRAP_M) - CLOUD_WRAP_M * 0.5;
    this.cloudDeck.position.set(cloudOffX, groundY, cloudOffZ);

    const altKm = Math.max(0, -originD / 1000);
    const skyMix = Math.min(1, altKm / 12);
    this.skyDome.uniforms.uZenithColor.value.copy(this.lowZenith).lerp(this.highZenith, skyMix);
    this.skyDome.uniforms.uMidColor.value.copy(this.lowMid).lerp(this.highMid, skyMix);
    this.skyDome.uniforms.uHorizonColor.value.copy(this.lowHorizon).lerp(this.highHorizon, skyMix);
    this.fog.color.copy(this.lowFog).lerp(this.highFog, skyMix);
    this.fog.density = 0.000046 - skyMix * 0.000024;
    (this.scene.background as Color).copy(this.skyDome.uniforms.uMidColor.value);

    const rig = this.fighterRig;
    nedDeltaToThree(fN - originN, fE - originE, fD - originD, rig.root.position);
    nedQuatToThree(frame[TF_F_Q0]!, frame[TF_F_Q1]!, frame[TF_F_Q2]!, frame[TF_F_Q3]!, rig.root.quaternion);

    const dE = frame[TF_F_DELTA_E]!;
    const dA = frame[TF_F_DELTA_A]!;
    const dR = frame[TF_F_DELTA_R]!;
    rig.leftElevator.rotation.x = dE;
    rig.rightElevator.rotation.x = dE;
    rig.rightAileron.rotation.x = -dA;
    rig.leftAileron.rotation.x = dA;
    for (let i = 0; i < rig.rudders.length; i++) {
      rig.rudders[i]!.rotation.y = -dR;
    }

    const nozzleCount = Math.round(frame[TF_F_NOZZLE_COUNT]!);
    const n0 = frame[TF_F_NOZZLE_0]!;
    const n1 = frame[TF_F_NOZZLE_1]!;
    const n2 = frame[TF_F_NOZZLE_2]!;
    const n3 = frame[TF_F_NOZZLE_3]!;
    const abMask = Math.round(frame[TF_F_AB_MASK]!);
    const throttle = frame[TF_F_THROTTLE]!;
    const spool = frame[TF_F_SPOOL]!;
    const simTime = frame[TF_TIME_SEC]!;
    const flicker = 0.94 + 0.06 * Math.sin(simTime * 52);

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
      nz.outerFlame.visible = visible;
      nz.innerCore.visible = visible && (isAb || flameIntensity > 0.45);

      const lenScale = (isAb ? 1.15 + throttle * 0.95 : 0.28 + flameIntensity * 0.52) * flicker;
      const radScale = isAb ? 1.12 : 0.72;
      nz.outerFlame.scale.set(radScale, radScale, lenScale);
      nz.innerCore.scale.set(isAb ? 1.05 : 0.65, isAb ? 1.05 : 0.65, lenScale * 0.85);

      const outerMat = nz.outerFlame.material as MeshBasicMaterial;
      outerMat.color.setHex(isAb ? 0x5aaeff : 0xff8b2e);
      outerMat.opacity = isAb ? 0.78 : 0.45;

      const coreMat = nz.innerCore.material as MeshBasicMaterial;
      coreMat.color.setHex(isAb ? 0xf2faff : 0xffe4b3);
      coreMat.opacity = isAb ? 0.94 : 0.55;

      for (let r = 0; r < nz.machRings.length; r++) {
        const ring = nz.machRings[r]!;
        ring.visible = isAb;
        if (isAb) {
          const pulse = 0.92 + 0.12 * Math.sin(simTime * 46 + r * 1.7);
          const shrink = 1 - r * 0.18;
          ring.scale.set(shrink * pulse, shrink * pulse, (0.85 + throttle * 0.35) * pulse);
        }
      }
    }

    rig.gearGroup.visible = frame[TF_F_GEAR_DEPLOYED]! > 0.5;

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

    for (let i = 0; i < vCount; i++) {
      const vr = this.vehicleRigs[i]!;
      const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
      const flags = Math.round(frame[base + V_OFF_FLAGS]!);
      const mounted = (flags & V_FLAG_MOUNTED) !== 0;
      const burning = (flags & V_FLAG_BURNING) !== 0;

      if (mounted) {
        const anchor = rig.hardpointAnchors[i];
        if (anchor) {
          this.tmpVecA.copy(anchor).applyQuaternion(rig.root.quaternion).add(rig.root.position);
          vr.root.position.copy(this.tmpVecA);
          vr.root.quaternion.copy(rig.root.quaternion);
          vr.root.visible = true;
          vr.flameOuter.visible = false;
          vr.flameCore.visible = false;
        } else {
          vr.root.visible = false;
        }
        if (vr.trail.count > 0) {
          resetAnchoredTrail(vr.trail);
        }
      } else {
        const vN = frame[base + V_OFF_POS_N]!;
        const vE = frame[base + V_OFF_POS_E]!;
        const vD = frame[base + V_OFF_POS_D]!;
        vr.root.visible = true;
        nedDeltaToThree(vN - originN, vE - originE, vD - originD, vr.root.position);
        nedQuatToThree(
          frame[base + V_OFF_Q0]!,
          frame[base + V_OFF_Q1]!,
          frame[base + V_OFF_Q2]!,
          frame[base + V_OFF_Q3]!,
          vr.root.quaternion
        );
        vr.flameOuter.visible = burning;
        vr.flameCore.visible = burning;
        if (burning) {
          vr.flameOuter.scale.set(1, 1, flicker);
          vr.flameCore.scale.set(1, 1, flicker);
        }
        const finE = frame[base + V_OFF_FIN_E]!;
        const finR = frame[base + V_OFF_FIN_R]!;
        for (let f = 0; f < vr.fins.length; f++) {
          vr.fins[f]!.rotation.x = (f % 2 === 0 ? finE : finR) * 0.8;
        }
        appendAndSyncAnchoredTrail(vr.trail, vN, vE, vD, 14, originN, originE, originD, true);
      }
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

    this.renderer.render(this.scene, this.camera);
    return true;
  }

  private updateCamera(frame: Float64Array, rig: FighterRig, activeVehicleIdx: number): void {
    const fPos = rig.root.position;
    const fQuat = rig.root.quaternion;

    if (this.cameraMode === 'cockpit') {
      this.tmpVecA.set(0, 1.05, -2.65).applyQuaternion(fQuat).add(fPos);
      this.tmpVecB.set(0, 0.85, -80).applyQuaternion(fQuat).add(fPos);
      this.tmpCamUp.set(0, 1, 0).applyQuaternion(fQuat);
      this.camera.position.copy(this.tmpVecA);
      this.camera.up.copy(this.tmpCamUp);
      this.camera.lookAt(this.tmpVecB);
      return;
    }

    if (this.cameraMode === 'missile' && activeVehicleIdx >= 0) {
      const vr = this.vehicleRigs[activeVehicleIdx]!;
      this.tmpVecA.set(0, 2.2, 8.5).applyQuaternion(vr.root.quaternion).add(vr.root.position);
      this.camera.position.copy(this.tmpVecA);
      this.camera.up.set(0, 1, 0);
      this.camera.lookAt(vr.root.position);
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
      this.tmpVecB.y += this.chaseDistance * 0.24;
    } else {
      this.tmpVecB.set(0, this.chaseDistance * 0.25, this.chaseDistance).applyQuaternion(fQuat);
    }

    this.smoothCamOffset.lerp(this.tmpVecB, 0.14);
    this.tmpCamPos.copy(fPos).add(this.smoothCamOffset);
    const minCamY = this.groundPlane.position.y + 1.4;
    if (this.tmpCamPos.y < minCamY) {
      this.tmpCamPos.y = minCamY;
    }
    this.camera.position.copy(this.tmpCamPos);
    this.camera.up.set(0, 1, 0);
    this.tmpCamTarget.copy(fPos);
    this.tmpCamTarget.y += 0.9;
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
      this.fighterRig.fuselageMat.map = null;
      this.scene.remove(this.fighterRig.root);
      disposeObjectTree(this.fighterRig.root);
      this.fighterRig = null;
    }
    for (const tex of this.skinTextureCache.values()) {
      tex.dispose();
    }
    this.skinTextureCache.clear();

    for (const vr of this.vehicleRigs) {
      this.scene.remove(vr.root);
      disposeObjectTree(vr.root);
      this.scene.remove(vr.trail.line);
      disposeObjectTree(vr.trail.line);
    }
    this.vehicleRigs = [];
    for (const m of this.targetMarkers) {
      this.scene.remove(m);
      disposeObjectTree(m);
    }
    this.targetMarkers = [];

    disposeObjectTree(this.skyDome.mesh);
    disposeObjectTree(this.groundPlane);
    disposeObjectTree(this.gridHelper);
    disposeObjectTree(this.runwayGroup);
    disposeObjectTree(this.cloudDeck);
    disposeObjectTree(this.fighterTrail.line);
    disposeObjectTree(this.wingtipTrails[0].line);
    disposeObjectTree(this.wingtipTrails[1].line);

    if (this.renderer) {
      this.renderer.domElement.removeEventListener('webglcontextlost', this.onContextLostBound);
      this.renderer.domElement.removeEventListener('webglcontextrestored', this.onContextRestoredBound);
      this.renderer.dispose();
      if (this.renderer.domElement.parentElement === this.container) {
        this.container.removeChild(this.renderer.domElement);
      }
    }
  }
}
