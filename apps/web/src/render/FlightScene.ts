import {
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  DoubleSide,
  DynamicDrawUsage,
  FogExp2,
  InstancedMesh,
  Line,
  LineBasicMaterial,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  NoToneMapping,
  OctahedronGeometry,
  PerspectiveCamera,
  Quaternion,
  RingGeometry,
  Scene,
  ShaderMaterial,
  Texture,
  Vector3,
  WebGLRenderer,
  type Material,
  type Object3D
} from 'three';
import type { AirframeKind, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';
import type { TacticalTargetScreen } from '../tactical/MissionDirector.js';
import {
  createAfterburnerPlumeMaterial,
  createAirframePanelTexture,
  createFighterRig,
  createMergedMissileGeometry,
  createMilitaryAirframeMaterial,
  mergeStaticGeometries,
  type AfterburnerPlumeUniforms,
  type FighterRig
} from './airframeBuilder.js';
import {
  LIGHTING_PRESETS,
  LIGHTING_PRESET_ORDER,
  SEA_SURFACE_Y,
  createDynamicOceanRig,
  createDynamicSkyDome,
  createWorldTerrainRig,
  sampleVisualTerrainHeight,
  type LightingPresetConfig,
  type LightingPresetId,
  type OceanRig,
  type SkyDomeRig,
  type WorldTerrainRig
} from './worldTerrain.js';
import {
  createVolumetricCloudSea,
  createWorldLandmarksRig,
  type VolumetricCloudRig,
  type WorldLandmarksRig
} from './worldLandmarks.js';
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
  TF_F_ALT,
  TF_F_DELTA_A,
  TF_F_DELTA_E,
  TF_F_DELTA_R,
  TF_F_GEAR_DEPLOYED,
  TF_F_MACH,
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

export {
  LIGHTING_PRESETS,
  LIGHTING_PRESET_ORDER,
  sampleVisualTerrainHeight,
  type LightingPresetConfig,
  type LightingPresetId
};

export type CameraMode = 'chase' | 'cockpit' | 'orbit' | 'missile';
export type RenderQualityTier = 'standard' | 'eco';

export interface RenderQualityProfile {
  readonly tier: RenderQualityTier;
  readonly maxPixelRatio: number;
  readonly antialias: boolean;
  readonly anisotropy: number;
  readonly cloudCount: number;
  readonly forestCount: number;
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
  readonly lightingPreset: LightingPresetId;
}

/**
 * 画质清晰度与世界密度预算分层：
 * - standard（默认高清档）：保留 2.5x 视网膜 DPR + 硬件 4x MSAA + 4x 各向异性 + 全量山脉/海面/地标/林带/立体云/精良座舱；
 * - eco（省电档）：保留主山脉与海面轮廓，缩减林带与云团实例数并回落至 1.0x DPR 供弱机切换。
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
      cloudCount: 8,
      forestCount: 70,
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
      cloudCount: 18,
      forestCount: 200,
      enableWingtipTrails: true,
      terrainGridOpacity: 0.14
    };
  }
  return {
    tier: 'standard',
    maxPixelRatio: 2.5,
    antialias: true,
    anisotropy: 4,
    cloudCount: 24,
    forestCount: 260,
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
 * 计算平滑钳位的座舱高 G 压椅、滚转微移与加力推背视点微惯性目标（零堆分配，严格锁在安全包线内防止穿模）
 */
export function computeCockpitInertiaTarget(
  nzG: number,
  rollInput: number,
  abActive: boolean,
  throttle: number,
  scale: number,
  out: { x: number; y: number; z: number }
): { x: number; y: number; z: number } {
  // 高 G 下沉（1G 巡航严格为 0，拉 7G 下沉约 -0.036*s，负 G 微微上浮 <= +0.018*s）
  const gDelta = nzG - 1.0;
  const targetY = Math.max(-0.042, Math.min(0.018, -gDelta * 0.0058)) * scale;
  // 加力推背微后移（<= +0.032*s）
  const pushFactor = abActive ? 1.0 : Math.max(0, throttle - 0.55) * 0.4;
  const targetZ = Math.max(0, Math.min(0.032, pushFactor * 0.028)) * scale;
  // 滚转横向微惯性（<= ±0.020*s）
  const targetX = Math.max(-0.02, Math.min(0.02, -rollInput * 0.018)) * scale;

  out.x = targetX;
  out.y = targetY;
  out.z = targetZ;
  return out;
}

/**
 * 跨音速音爆水汽凝结锥强度（Mach 0.92~1.06 且高度 < 6000m）
 */
export function computeTransonicVaporIntensity(mach: number, altM: number): number {
  if (!Number.isFinite(mach) || !Number.isFinite(altM)) return 0;
  if (mach < 0.92 || mach > 1.06 || altM > 6000) return 0;
  const machBell = 1.0 - Math.min(1, Math.abs(mach - 0.99) / 0.07);
  const altFade = Math.max(0, Math.min(1, 1.0 - altM / 6000));
  return machBell * machBell * (0.45 + 0.55 * altFade);
}

/**
 * O(1) 镜像滑动窗口局部锚点航迹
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

const FIGHTER_TRAIL_POINTS = 200;
const WINGTIP_TRAIL_POINTS = 72;
const VEHICLE_TRAIL_POINTS = 150;
const MAX_CLOUD_INSTANCES = 24;
const MAX_FOREST_INSTANCES = 260;
const OCEAN_SNAP_Z_M = 2000;
const TRAIL_REANCHOR_DIST_M = 16000;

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
 * 完整战术空域 + DCS 级 3D 座舱极轻量渲染管线：
 * - 双层同心零蠕动 3D 立体山脉/峡谷（2 DC）+ 单 Pass 动态波光海岸海面与解析航母尾迹（1 DC）；
 * - 完整空军基地（2 DC）+ 近海航母打击群（2 DC）+ 跨湾大桥/山顶雷达站（1 DC）+ 贴地林带（1 DC）；
 * - 立体交叉体积云海（1 DC）+ 三档实时光照（晴昼 / 黄金黄昏 / 暮色微光）+ 跨音速音爆云锥；
 * - 三机型 DCS 级 3D 驾驶舱（发光 MFD、光学 HUD 组合器玻璃、风挡拱框、Su-35 IRST、高 G 压椅惯性）。
 */
export class FlightScene {
  private readonly container: HTMLElement;
  private readonly renderer: WebGLRenderer | null;
  private readonly scene: Scene;
  private readonly camera: PerspectiveCamera;
  private readonly fog: FogExp2;

  private readonly skyDome: SkyDomeRig;
  private readonly worldTerrain: WorldTerrainRig;
  private readonly ocean: OceanRig;
  private readonly landmarks: WorldLandmarksRig;
  private readonly cloudSea: VolumetricCloudRig;

  private readonly skinTextureCache = new Map<AirframeKind, CanvasTexture>();

  private fighterRig: FighterRig | null = null;
  private missileInstancedMesh: InstancedMesh | null = null;
  private missileMat: ShaderMaterial | null = null;
  private vehicleSlots: VehicleSlot[] = [];
  private targetMarkers: Mesh[] = [];
  private currentMeta: ScenarioRuntimeMeta | null = null;

  private readonly fighterTrail: AnchoredTrail;
  private readonly wingtipTrails: readonly [AnchoredTrail, AnchoredTrail];

  private lightingPresetId: LightingPresetId = 'day';
  private lightingConfig: LightingPresetConfig = LIGHTING_PRESETS.day;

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
  private readonly tmpInertiaTarget = { x: 0, y: 0, z: 0 };
  private readonly smoothCockpitInertia = { x: 0, y: 0, z: 0 };
  private readonly smoothCamOffset = new Vector3(0, 5.2, 21);
  private readonly benchPixelBuf = new Uint8Array(4);
  private timerExt: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null = null;
  private pendingGpuQueries: WebGLQuery[] = [];
  private gpuMsEma: number | null = null;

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
    this.scene.background = this.lightingConfig.lowMid.clone();
    this.fog = new FogExp2(
      this.lightingConfig.lowFog.getHex(),
      this.lightingConfig.fogDensityBase
    );
    this.scene.fog = this.fog;

    this.camera = new PerspectiveCamera(
      56,
      (container.clientWidth || 1280) / Math.max(1, container.clientHeight || 720),
      0.24,
      58000
    );

    this.skyDome = createDynamicSkyDome(this.lightingConfig);
    this.scene.add(this.skyDome.mesh);

    this.worldTerrain = createWorldTerrainRig(
      this.lightingConfig,
      this.qualityProfile.terrainGridOpacity,
      this.hardwareAnisotropy
    );
    this.scene.add(this.worldTerrain.nearMesh);
    this.scene.add(this.worldTerrain.farMesh);

    this.ocean = createDynamicOceanRig(this.lightingConfig);
    this.scene.add(this.ocean.mesh);

    this.landmarks = createWorldLandmarksRig(
      this.lightingConfig,
      this.hardwareAnisotropy,
      MAX_FOREST_INSTANCES
    );
    this.landmarks.forestMesh.count = Math.min(
      this.landmarks.maxForestInstances,
      this.qualityProfile.forestCount
    );
    this.scene.add(this.landmarks.root);

    this.cloudSea = createVolumetricCloudSea(this.lightingConfig, MAX_CLOUD_INSTANCES);
    this.cloudSea.mesh.count = Math.min(MAX_CLOUD_INSTANCES, this.qualityProfile.cloudCount);
    this.scene.add(this.cloudSea.mesh);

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

  public getLightingPreset(): LightingPresetId {
    return this.lightingPresetId;
  }

  public setLightingPreset(presetId: LightingPresetId): void {
    const next = LIGHTING_PRESETS[presetId];
    if (!next || this.lightingPresetId === presetId) return;
    this.lightingPresetId = presetId;
    this.lightingConfig = next;
    this.applyLightingUniforms(0);
    this.sceneDirty = true;
  }

  /**
   * 将三档动态光照（晴昼 / 黄金黄昏 / 暮色微光）同步到天空、双层地形、动态海面、基地/航母/地标自发光、立体云海、战机与座舱
   */
  private applyLightingUniforms(altKm: number): void {
    const cfg = this.lightingConfig;
    const skyMix = Math.min(1, Math.max(0, altKm / 12));

    this.skyDome.uniforms.uZenithColor.value.copy(cfg.lowZenith).lerp(cfg.highZenith, skyMix);
    this.skyDome.uniforms.uMidColor.value.copy(cfg.lowMid).lerp(cfg.highMid, skyMix);
    this.skyDome.uniforms.uHorizonColor.value.copy(cfg.lowHorizon).lerp(cfg.highHorizon, skyMix);
    this.skyDome.uniforms.uGroundColor.value.copy(cfg.ambientGround);
    this.skyDome.uniforms.uSunDir.value.copy(cfg.sunDir);
    this.skyDome.uniforms.uSunColor.value.copy(cfg.sunColor);
    this.skyDome.uniforms.uCirrusTint.value.copy(cfg.cirrusTint);

    this.fog.color.copy(cfg.lowFog).lerp(cfg.highFog, skyMix);
    this.fog.density = cfg.fogDensityBase * (1.0 - skyMix * 0.56);
    (this.scene.background as Color).copy(this.skyDome.uniforms.uMidColor.value);

    // 同步双层地形
    for (const u of [this.worldTerrain.nearUniforms, this.worldTerrain.farUniforms]) {
      u.uHorizonColor.value.copy(this.skyDome.uniforms.uHorizonColor.value);
      u.uSunDir.value.copy(cfg.sunDir);
      u.uSunColor.value.copy(cfg.sunColor);
      u.uAmbientSky.value.copy(cfg.ambientSky);
      u.uAmbientGround.value.copy(cfg.ambientGround);
      u.uFogDensity.value = this.fog.density;
    }

    // 同步动态海面
    this.ocean.uniforms.uSunDir.value.copy(cfg.sunDir);
    this.ocean.uniforms.uSunColor.value.copy(cfg.sunColor);
    this.ocean.uniforms.uHorizonColor.value.copy(this.skyDome.uniforms.uHorizonColor.value);
    this.ocean.uniforms.uSkyColor.value.copy(this.skyDome.uniforms.uMidColor.value);
    this.ocean.uniforms.uWaterDeep.value.copy(cfg.waterDeep);
    this.ocean.uniforms.uWaterShallow.value.copy(cfg.waterShallow);
    this.ocean.uniforms.uFogDensity.value = this.fog.density;

    // 同步空军基地、航母打击群、桥梁、山顶雷达与针叶林
    for (const mat of this.landmarks.structureMaterials) {
      const u = mat.uniforms;
      (u.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (u.uSunColor!.value as Color).copy(cfg.sunColor);
      (u.uAmbientSky!.value as Color).copy(cfg.ambientSky);
      (u.uAmbientGround!.value as Color).copy(cfg.ambientGround);
      (u.uFogColor!.value as Color).copy(this.fog.color);
      u.uFogDensity!.value = this.fog.density;
      u.uEmissiveBoost!.value = cfg.lightEmissiveBoost;
    }
    for (const mat of this.landmarks.deckMaterials) {
      const u = mat.uniforms;
      (u.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (u.uSunColor!.value as Color).copy(cfg.sunColor);
      (u.uAmbientSky!.value as Color).copy(cfg.ambientSky);
      (u.uAmbientGround!.value as Color).copy(cfg.ambientGround);
      (u.uFogColor!.value as Color).copy(this.fog.color);
      u.uFogDensity!.value = this.fog.density;
      u.uEmissiveBoost!.value = cfg.lightEmissiveBoost;
    }

    // 同步立体体积云海
    this.cloudSea.uniforms.uSunDir.value.copy(cfg.sunDir);
    this.cloudSea.uniforms.uCloudTop.value.copy(cfg.cloudTop);
    this.cloudSea.uniforms.uCloudBottom.value.copy(cfg.cloudBottom);
    this.cloudSea.uniforms.uHorizonColor.value.copy(this.skyDome.uniforms.uHorizonColor.value);
    this.cloudSea.uniforms.uFogDensity.value = this.fog.density;

    // 同步战机蒙皮、座舱盖、3D 座舱、航行灯、跨音速云锥与验证弹
    if (this.fighterRig) {
      const rig = this.fighterRig;
      const afUni = rig.airframeMat.uniforms;
      (afUni.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (afUni.uSunColor!.value as Color).copy(cfg.sunColor);
      (afUni.uFogColor!.value as Color).copy(this.fog.color);
      afUni.uFogDensity!.value = this.fog.density;
      (afUni.uSkyColor!.value as Color)
        .copy(cfg.ambientSky)
        .lerp(this.skyDome.uniforms.uHorizonColor.value, 0.28);
      (afUni.uGroundBounce!.value as Color).copy(cfg.ambientGround);

      (rig.canopyMat.uniforms.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (rig.canopyMat.uniforms.uSunColor!.value as Color).copy(cfg.sunColor);

      const cp = rig.cockpitRig;
      (cp.structureMat.uniforms.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (cp.structureMat.uniforms.uSunColor!.value as Color).copy(cfg.sunColor);
      (cp.structureMat.uniforms.uAmbientSky!.value as Color).copy(cfg.ambientSky);
      (cp.structureMat.uniforms.uAmbientGround!.value as Color).copy(cfg.ambientGround);

      (cp.panelMat.uniforms.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (cp.panelMat.uniforms.uSunColor!.value as Color).copy(cfg.sunColor);
      (cp.panelMat.uniforms.uAmbientSky!.value as Color).copy(cfg.ambientSky);
      cp.panelMat.uniforms.uEmissiveBoost!.value = cfg.lightEmissiveBoost;

      (cp.hudGlassMat.uniforms.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (cp.hudGlassMat.uniforms.uSunColor!.value as Color).copy(cfg.sunColor);

      rig.navLightsMat.uniforms.uEmissiveBoost!.value = cfg.lightEmissiveBoost;
      (rig.vaporConeMat.uniforms.uSunColor!.value as Color).copy(cfg.sunColor);
    }

    if (this.missileMat) {
      (this.missileMat.uniforms.uSunDir!.value as Vector3).copy(cfg.sunDir);
      (this.missileMat.uniforms.uSunColor!.value as Color).copy(cfg.sunColor);
      (this.missileMat.uniforms.uFogColor!.value as Color).copy(this.fog.color);
      this.missileMat.uniforms.uFogDensity!.value = this.fog.density;
    }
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
      anisotropy: this.hardwareAnisotropy,
      lightingPreset: this.lightingPresetId
    };
  }

  /**
   * 绕过屏幕 60Hz VSync 限制的真机无锁压测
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
    this.syncInstanceBudgets();
  }

  private syncInstanceBudgets(): void {
    const scaleFactor = this.drsScale < 0.78 ? 0.65 : 1.0;
    this.cloudSea.mesh.count = Math.min(
      MAX_CLOUD_INSTANCES,
      Math.max(6, Math.round(this.qualityProfile.cloudCount * scaleFactor))
    );
    this.landmarks.forestMesh.count = Math.min(
      this.landmarks.maxForestInstances,
      Math.max(50, Math.round(this.qualityProfile.forestCount * scaleFactor))
    );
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
    this.syncInstanceBudgets();
    this.worldTerrain.nearUniforms.uGridOpacity.value = this.qualityProfile.terrainGridOpacity;
    this.worldTerrain.farUniforms.uGridOpacity.value = 0;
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
      this.smoothCockpitInertia.x = 0;
      this.smoothCockpitInertia.y = 0;
      this.smoothCockpitInertia.z = 0;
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
      this.lightingConfig.sunDir,
      this.fog.color,
      this.fog.density,
      this.hardwareAnisotropy
    );
    this.scene.add(this.fighterRig.root);

    if (targetVehicleCount > 0) {
      const isMr = meta.vehicleKinds[0] === 'mr_glide';
      const missileGeo = createMergedMissileGeometry(isMr);
      const missileMat = createMilitaryAirframeMaterial(
        null,
        this.lightingConfig.sunDir,
        this.fog.color,
        this.fog.density
      );
      const inst = new InstancedMesh(missileGeo, missileMat, targetVehicleCount);
      inst.frustumCulled = false;
      inst.instanceMatrix.setUsage(DynamicDrawUsage);
      this.scene.add(inst);
      this.missileInstancedMesh = inst;
      this.missileMat = missileMat;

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

    this.applyLightingUniforms(0);
    this.smoothCamOffset.set(0, this.chaseDistance * 0.24, this.chaseDistance);
    this.clearTrails();

    // 预热编译尾焰、3D 座舱与音爆云锥着色器，杜绝首次切换时卡顿尖峰
    if (this.renderer && this.fighterRig) {
      const rig = this.fighterRig;
      const prevCockpit = rig.cockpitFrame.visible;
      const prevVapor = rig.vaporConeMesh.visible;
      rig.cockpitFrame.visible = true;
      rig.vaporConeMesh.visible = true;
      for (const nz of rig.nozzles) nz.plumeMesh.visible = true;
      this.renderer.compile(this.scene, this.camera);
      rig.cockpitFrame.visible = prevCockpit;
      rig.vaporConeMesh.visible = prevVapor;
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

    const simTime = frame[TF_TIME_SEC]!;
    const groundY = originD;

    // 1. 双层同心零蠕动地形吸附更新（世界偏移按各自网格单元步长取整，根除高速飞行山体蠕动）
    const nearStep = this.worldTerrain.nearCellM;
    const nearSnapX = Math.round(originE / nearStep) * nearStep;
    const nearSnapZ = Math.round(-originN / nearStep) * nearStep;
    this.worldTerrain.nearMesh.position.set(nearSnapX - originE, groundY, nearSnapZ + originN);
    this.worldTerrain.nearUniforms.uSnapWorldXZ.value.set(nearSnapX, nearSnapZ);

    const farStep = this.worldTerrain.farCellM;
    const farSnapX = Math.round(originE / farStep) * farStep;
    const farSnapZ = Math.round(-originN / farStep) * farStep;
    this.worldTerrain.farMesh.position.set(farSnapX - originE, groundY, farSnapZ + originN);
    this.worldTerrain.farUniforms.uSnapWorldXZ.value.set(farSnapX, farSnapZ);

    // 2. 单 Pass 动态海面同步（东侧海域严格与盆地分离，含航母/护航舰实时解析尾迹）
    const oceanSnapZ = Math.round(-originN / OCEAN_SNAP_Z_M) * OCEAN_SNAP_Z_M;
    this.ocean.mesh.position.set(1260 - originE, groundY + SEA_SURFACE_Y, oceanSnapZ + originN);
    this.ocean.uniforms.uWorldOffsetXZ.value.set(1260, oceanSnapZ);
    this.ocean.uniforms.uTime.value = simTime;

    // 3. 宏大世界地标群（空军基地 + 航母打击群 + 跨湾大桥 + 山顶雷达 + 贴地针叶林带）
    this.landmarks.root.position.set(-originE, groundY, originN);

    // 4. 立体体积云海环绕同步
    const wrapM = this.cloudSea.wrapSizeM;
    const cloudOffX = -(((originE % wrapM) + wrapM) % wrapM) + wrapM * 0.5;
    const cloudOffZ = (((originN % wrapM) + wrapM) % wrapM) - wrapM * 0.5;
    this.cloudSea.mesh.position.set(cloudOffX, groundY, cloudOffZ);

    // 5. 高度感知 + 三档动态光照全场景同步
    const altKm = Math.max(0, -originD / 1000);
    this.skyDome.uniforms.uTime.value = simTime;
    this.applyLightingUniforms(altKm);

    const rig = this.fighterRig;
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

    // 矢量喷口与单 DC 程序化马赫钻石尾焰
    const nozzleCount = Math.round(frame[TF_F_NOZZLE_COUNT]!);
    const n0 = frame[TF_F_NOZZLE_0]!;
    const n1 = frame[TF_F_NOZZLE_1]!;
    const n2 = frame[TF_F_NOZZLE_2]!;
    const n3 = frame[TF_F_NOZZLE_3]!;
    const abMask = Math.round(frame[TF_F_AB_MASK]!);
    const throttle = frame[TF_F_THROTTLE]!;
    const spool = frame[TF_F_SPOOL]!;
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

    // 跨音速音爆水汽凝结锥（Mach 0.92~1.06 且 < 6000m）& 航行频闪灯
    const mach = frame[TF_F_MACH]!;
    const altM = frame[TF_F_ALT]!;
    const isCockpit = this.cameraMode === 'cockpit';
    const vaporIntensity = isCockpit ? 0 : computeTransonicVaporIntensity(mach, altM);
    rig.vaporConeMesh.visible = vaporIntensity > 0.02;
    if (rig.vaporConeMesh.visible) {
      rig.vaporConeMat.uniforms.uOpacity!.value = vaporIntensity;
      rig.vaporConeMat.uniforms.uTime!.value = simTime;
    }

    // 垂尾防撞灯 1.2Hz 双闪脉冲
    const strobeCycle = (simTime * 1.25) % 1.0;
    const strobeOn = strobeCycle < 0.09 || (strobeCycle > 0.16 && strobeCycle < 0.24) ? 1.0 : 0.0;
    rig.navLightsMat.uniforms.uStrobe!.value = strobeOn;

    rig.gearGroup.visible = frame[TF_F_GEAR_DEPLOYED]! > 0.5;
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

    this.updateCamera(frame, rig, activeVehicleIdx, originN, originE, groundY);
    this.skyDome.mesh.position.copy(this.camera.position);

    // 零 GC 3D->2D 目标投影桥接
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

  private clampCameraAboveTerrain(
    camPos: Vector3,
    originN: number,
    originE: number,
    groundY: number,
    clearanceM: number
  ): void {
    const camWorldX = originE + camPos.x;
    const camWorldZ = -originN + camPos.z;
    const terrainH = Math.max(SEA_SURFACE_Y, sampleVisualTerrainHeight(camWorldX, camWorldZ));
    const minCamY = groundY + terrainH + clearanceM;
    if (camPos.y < minCamY) {
      camPos.y = minCamY;
    }
  }

  private updateCamera(
    frame: Float64Array,
    rig: FighterRig,
    activeVehicleIdx: number,
    originN: number,
    originE: number,
    groundY: number
  ): void {
    const fPos = rig.root.position;
    const fQuat = rig.root.quaternion;

    if (this.cameraMode === 'cockpit') {
      const scale = rig.kind === 'su35' ? 1.28 : rig.kind === 'fa18_harv' ? 1.1 : 1.0;
      const alphaDeg = (frame[TF_F_ALPHA]! * 180) / Math.PI;
      const nzG = frame[TF_F_NZ]!;
      const abActive = Math.round(frame[TF_F_AB_MASK]!) > 0;
      const throttle = frame[TF_F_THROTTLE]!;
      const rollIn = frame[TF_F_DELTA_A]!;

      const buffet = computeCockpitBuffetOffset(alphaDeg, nzG, frame[TF_TIME_SEC]!, this.tmpBuffet);
      const tgt = computeCockpitInertiaTarget(
        nzG,
        rollIn,
        abActive,
        throttle,
        scale,
        this.tmpInertiaTarget
      );
      this.smoothCockpitInertia.x += (tgt.x - this.smoothCockpitInertia.x) * 0.12;
      this.smoothCockpitInertia.y += (tgt.y - this.smoothCockpitInertia.y) * 0.12;
      this.smoothCockpitInertia.z += (tgt.z - this.smoothCockpitInertia.z) * 0.12;

      const eyeX = this.smoothCockpitInertia.x + buffet.x;
      const eyeY = 0.98 * scale + this.smoothCockpitInertia.y + buffet.y;
      const eyeZ = -2.52 * scale + this.smoothCockpitInertia.z;

      this.tmpVecA.set(eyeX, eyeY, eyeZ).applyQuaternion(fQuat).add(fPos);
      this.tmpVecB
        .set(eyeX * 1.4, 0.90 * scale + this.smoothCockpitInertia.y * 0.6 + buffet.y * 2.0, -80)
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
      this.clampCameraAboveTerrain(this.tmpCamPos, originN, originE, groundY, 2.0);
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
    this.clampCameraAboveTerrain(this.tmpCamPos, originN, originE, groundY, 2.0);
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
    disposeObjectTree(this.worldTerrain.nearMesh);
    disposeObjectTree(this.worldTerrain.farMesh);
    disposeObjectTree(this.ocean.mesh);
    disposeObjectTree(this.landmarks.root);
    disposeObjectTree(this.cloudSea.mesh);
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
