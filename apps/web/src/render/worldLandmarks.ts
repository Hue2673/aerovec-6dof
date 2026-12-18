import {
  BoxGeometry,
  BufferGeometry,
  CanvasTexture,
  ClampToEdgeWrapping,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  ExtrudeGeometry,
  Group,
  IcosahedronGeometry,
  InstancedMesh,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  PlaneGeometry,
  Quaternion,
  SRGBColorSpace,
  ShaderMaterial,
  Shape,
  Vector3
} from 'three';
import { ACES_TONEMAP_GLSL, mergeStaticGeometries, type StaticGeoPart } from './airframeBuilder.js';
import {
  BRIDGE_EAST_X,
  BRIDGE_WEST_X,
  BRIDGE_WORLD_Z,
  CARRIER_WORLD_X,
  CARRIER_WORLD_Z,
  ESCORT_1_WORLD_X,
  ESCORT_1_WORLD_Z,
  ESCORT_2_WORLD_X,
  ESCORT_2_WORLD_Z,
  SEA_SURFACE_Y,
  SUMMIT_RADAR_X,
  SUMMIT_RADAR_Z,
  sampleCoastlineX,
  sampleVisualTerrainHeight,
  type LightingPresetConfig
} from './worldTerrain.js';

export interface WorldStructureUniforms {
  uSunDir: { value: Vector3 };
  uSunColor: { value: Color };
  uAmbientSky: { value: Color };
  uAmbientGround: { value: Color };
  uFogColor: { value: Color };
  uFogDensity: { value: number };
  uEmissiveBoost: { value: number };
  [uniform: string]: { value: unknown };
}

export interface TexturedDeckUniforms extends WorldStructureUniforms {
  uMap: { value: CanvasTexture | null };
  uHasMap: { value: number };
  uGlowColor: { value: Color };
}

export interface VolumetricCloudUniforms {
  uMap: { value: CanvasTexture | null };
  uSunDir: { value: Vector3 };
  uCloudTop: { value: Color };
  uCloudBottom: { value: Color };
  uHorizonColor: { value: Color };
  uFogDensity: { value: number };
  [uniform: string]: { value: unknown };
}

export interface WorldLandmarksRig {
  readonly root: Group;
  readonly airbaseGroup: Group;
  readonly carrierGroup: Group;
  readonly landmarksMesh: Mesh;
  readonly forestMesh: InstancedMesh;
  readonly maxForestInstances: number;
  readonly structureMaterials: readonly ShaderMaterial[];
  readonly deckMaterials: readonly ShaderMaterial[];
}

export interface VolumetricCloudRig {
  readonly mesh: InstancedMesh;
  readonly uniforms: VolumetricCloudUniforms;
  readonly maxInstances: number;
  readonly wrapSizeM: number;
}

const _pos = new Vector3();
const _quat = new Quaternion();
const _scl = new Vector3(1, 1, 1);

function makeMat4(
  x: number,
  y: number,
  z: number,
  rx = 0,
  ry = 0,
  rz = 0,
  sx = 1,
  sy = 1,
  sz = 1
): Matrix4 {
  const m = new Matrix4();
  _pos.set(x, y, z);
  _scl.set(sx, sy, sz);
  const cx = Math.cos(rx * 0.5);
  const sxr = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5);
  const syr = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5);
  const szr = Math.sin(rz * 0.5);
  _quat.set(
    sxr * cy * cz + cx * syr * szr,
    cx * syr * cz - sxr * cy * szr,
    cx * cy * szr + sxr * syr * cz,
    cx * cy * cz - sxr * syr * szr
  );
  return m.compose(_pos, _quat, _scl);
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
 * 共享单 Pass 建筑/舰船/地标着色器（支持 InstancedMesh 与普通合批 Mesh）：
 * - aColorMetal.a <= 1.0：普通金属/混凝土受光表面；
 * - aColorMetal.a > 1.5：自发光灯具（跑道进近灯、塔台窗、航母灯、桥梁航标），随 uEmissiveBoost 在黄昏/暮色下璀璨点亮！
 */
export function createWorldStructureMaterial(
  preset: LightingPresetConfig,
  polygonOffset = false
): ShaderMaterial {
  const uniforms: WorldStructureUniforms = {
    uSunDir: { value: preset.sunDir.clone() },
    uSunColor: { value: preset.sunColor.clone() },
    uAmbientSky: { value: preset.ambientSky.clone() },
    uAmbientGround: { value: preset.ambientGround.clone() },
    uFogColor: { value: preset.lowFog.clone() },
    uFogDensity: { value: preset.fogDensityBase },
    uEmissiveBoost: { value: preset.lightEmissiveBoost }
  };

  return new ShaderMaterial({
    uniforms,
    polygonOffset,
    polygonOffsetFactor: polygonOffset ? -1 : 0,
    polygonOffsetUnits: polygonOffset ? -1 : 0,
    vertexShader: `
      attribute vec4 aColorMetal;
      varying vec3 vNormalW;
      varying vec4 vColorMetal;
      varying float vViewDist;
      void main() {
        vColorMetal = aColorMetal;
        vec4 localPos = vec4(position, 1.0);
        vec3 localNorm = normal;
        #ifdef USE_INSTANCING
          localPos = instanceMatrix * localPos;
          localNorm = mat3(instanceMatrix) * localNorm;
        #endif
        vNormalW = normalize(mat3(modelMatrix) * localNorm);
        vec4 wp = modelMatrix * localPos;
        vec4 mv = viewMatrix * wp;
        vViewDist = length(mv.xyz);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientSky;
      uniform vec3 uAmbientGround;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform float uEmissiveBoost;
      varying vec3 vNormalW;
      varying vec4 vColorMetal;
      varying float vViewDist;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 baseCol = vColorMetal.rgb;
        float tag = vColorMetal.a;
        vec3 col;
        if (tag > 1.5) {
          // 助航灯 / 塔台玻璃 / 桥梁警示灯：在黄昏与暮色下强劲自发光
          float glow = 0.72 + uEmissiveBoost * 1.35;
          col = baseCol * glow;
        } else {
          vec3 N = normalize(vNormalW);
          vec3 L = normalize(uSunDir);
          float ndl = max(dot(N, L), 0.0);
          float hemi = N.y * 0.5 + 0.5;
          vec3 ambient = mix(uAmbientGround, uAmbientSky, hemi) * 0.52;
          vec3 diffuse = uSunColor * (ndl * 1.10);
          col = baseCol * (ambient + diffuse);
        }

        float fd = uFogDensity * vViewDist;
        float fogMix = clamp(1.0 - 1.0 / (1.0 + fd * (1.0 + 0.45 * fd)), 0.0, 1.0);
        col = mix(col, uFogColor, fogMix * (tag > 1.5 ? 0.45 : 1.0));
        col = acesToneMap(col * 1.04);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });
}

function createTexturedDeckMaterial(
  tex: CanvasTexture | null,
  preset: LightingPresetConfig,
  glowHex: number
): ShaderMaterial {
  const uniforms: TexturedDeckUniforms = {
    uMap: { value: tex },
    uHasMap: { value: tex ? 1.0 : 0.0 },
    uSunDir: { value: preset.sunDir.clone() },
    uSunColor: { value: preset.sunColor.clone() },
    uAmbientSky: { value: preset.ambientSky.clone() },
    uAmbientGround: { value: preset.ambientGround.clone() },
    uFogColor: { value: preset.lowFog.clone() },
    uFogDensity: { value: preset.fogDensityBase },
    uEmissiveBoost: { value: preset.lightEmissiveBoost },
    uGlowColor: { value: new Color(glowHex) }
  };

  return new ShaderMaterial({
    uniforms,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -2,
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying float vViewDist;
      void main() {
        vUv = uv;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vec4 mv = viewMatrix * modelMatrix * vec4(position, 1.0);
        vViewDist = length(mv.xyz);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform float uHasMap;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientSky;
      uniform vec3 uAmbientGround;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform float uEmissiveBoost;
      uniform vec3 uGlowColor;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying float vViewDist;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 albedo = vec3(0.22, 0.25, 0.28);
        if (uHasMap > 0.5) {
          albedo = texture2D(uMap, vUv).rgb;
        }
        vec3 N = normalize(vNormalW);
        vec3 L = normalize(uSunDir);
        float ndl = max(dot(N, L), 0.0);
        vec3 lit = albedo * (mix(uAmbientGround, uAmbientSky, 0.72) * 0.48 + uSunColor * (ndl * 1.08));

        // 跑道/甲板高亮标线在暮色下保持清晰辨识微光
        float luma = dot(albedo, vec3(0.299, 0.587, 0.114));
        float markGlow = smoothstep(0.66, 0.88, luma) * uEmissiveBoost * 0.24;
        vec3 col = lit + uGlowColor * markGlow;

        float fd = uFogDensity * vViewDist;
        float fogMix = clamp(1.0 - 1.0 / (1.0 + fd * (1.0 + 0.45 * fd)), 0.0, 1.0);
        col = mix(col, uFogColor, fogMix);
        col = acesToneMap(col * 1.04);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 512x1024 高清军用主跑道贴图（沥青磨损 + 接地区胎痕 + 斑马线 + 瞄准点 + 36/18 编号）
 */
function createBakedRunwayTexture(maxAnisotropy = 4): CanvasTexture | null {
  const pair = makeCanvas(512, 1024);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  const grad = ctx.createLinearGradient(0, 0, 512, 0);
  grad.addColorStop(0.0, '#4a5258');
  grad.addColorStop(0.07, '#343b43');
  grad.addColorStop(0.5, '#2d333b');
  grad.addColorStop(0.93, '#343b43');
  grad.addColorStop(1.0, '#4a5258');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 1024);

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

  ctx.fillStyle = '#d8e0e8';
  ctx.fillRect(34, 10, 8, 1004);
  ctx.fillRect(470, 10, 8, 1004);

  for (const baseY of [26, 948]) {
    for (let k = -4; k <= 4; k++) {
      if (k === 0) continue;
      ctx.fillRect(256 + k * 42 - 11, baseY, 22, 50);
    }
  }
  for (const aimY of [168, 796]) {
    ctx.fillRect(132, aimY, 44, 60);
    ctx.fillRect(336, aimY, 44, 60);
  }
  for (let y = 110; y < 914; y += 54) {
    ctx.fillRect(251, y, 10, 28);
  }

  ctx.font = '700 42px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#d4dce6';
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
 * 512x512 航空母舰斜角飞行甲板预烘焙贴图（非滑防滑钢甲板 + 斜角降落跑道 + 4 条弹射轨道 + 4 道阻拦索 + 舰艏 76 舷号）
 */
function createBakedCarrierDeckTexture(maxAnisotropy = 4): CanvasTexture | null {
  const pair = makeCanvas(512, 512);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  // 深铁灰防滑甲板底漆
  ctx.fillStyle = '#2d333b';
  ctx.fillRect(0, 0, 512, 512);

  // 甲板磨损斑块与胎痕
  let seed = 76123;
  for (let i = 0; i < 160; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const x = seed % 512;
    const y = (seed >>> 9) % 512;
    const w = 10 + ((seed >>> 18) % 32);
    const h = 14 + ((seed >>> 22) % 44);
    ctx.fillStyle = i % 2 === 0 ? 'rgba(18, 22, 28, 0.24)' : 'rgba(92, 102, 114, 0.14)';
    ctx.fillRect(x, y, w, h);
  }

  // 右舷安全停机界线（黄白线）
  ctx.strokeStyle = '#d6b44c';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(392, 24);
  ctx.lineTo(392, 492);
  ctx.stroke();

  // 舰艏两条主弹射器轨道
  ctx.strokeStyle = '#626d78';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(232, 32);
  ctx.lineTo(256, 218);
  ctx.moveTo(304, 32);
  ctx.lineTo(318, 218);
  ctx.stroke();

  // 舰艏白色舷号 "76"
  ctx.font = '800 54px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#dce4ec';
  ctx.fillText('76', 268, 72);

  // 斜角降落飞行跑道（~9° 左偏斜角甲板）
  ctx.save();
  ctx.translate(215, 315);
  ctx.rotate(-0.155);

  // 降落区深色橡胶着舰胎痕
  ctx.fillStyle = 'rgba(14, 16, 20, 0.42)';
  ctx.fillRect(-52, -165, 104, 330);

  // 左右红白红界线
  ctx.fillStyle = '#dfe6ee';
  ctx.fillRect(-62, -185, 8, 370);
  ctx.fillRect(54, -185, 8, 370);
  ctx.fillStyle = '#d9483b';
  ctx.fillRect(-53, -185, 5, 370);
  ctx.fillRect(48, -185, 5, 370);

  // 中心虚线（琥珀黄白交替）
  ctx.fillStyle = '#f2d06b';
  for (let y = -168; y < 176; y += 30) {
    ctx.fillRect(-4, y, 8, 18);
  }

  // 4 道阻拦索钢缆
  ctx.strokeStyle = '#a4b2c0';
  ctx.lineWidth = 3;
  for (let w = 0; w < 4; w++) {
    const wy = 78 + w * 22;
    ctx.beginPath();
    ctx.moveTo(-54, wy);
    ctx.lineTo(54, wy);
    ctx.stroke();
  }
  ctx.restore();

  // 舰艉停机区红白警戒线
  ctx.strokeStyle = '#e35648';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(118, 498);
  ctx.lineTo(390, 498);
  ctx.stroke();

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
 * 添加弧顶加固机堡（HAS：半圆柱混凝土拱顶 + 两侧支撑扶壁 + 深色防爆机库门）
 */
function pushArchedHangar(
  parts: StaticGeoPart[],
  x: number,
  z: number,
  facingSign: 1 | -1,
  width = 34,
  length = 42,
  archHeight = 13.5
): void {
  // 两侧垂直混凝土护墙
  parts.push({
    geometry: new BoxGeometry(width, archHeight * 0.45, length),
    matrix: makeMat4(x, archHeight * 0.225, z),
    color: 0x5c6670,
    metalness: 0.12
  });
  // 弧形混凝土拱顶（半圆柱）
  const archGeo = new CylinderGeometry(
    length * 0.5,
    length * 0.5,
    width,
    10,
    1,
    false,
    0,
    Math.PI
  );
  archGeo.rotateZ(Math.PI / 2);
  archGeo.scale(1.0, (archHeight * 0.65) / (length * 0.5), 1.0);
  parts.push({
    geometry: archGeo,
    matrix: makeMat4(x, archHeight * 0.44, z),
    color: 0x48525c,
    metalness: 0.16
  });
  // 面向跑道侧的深色防爆门洞 + 上方警示灯
  const doorX = x + facingSign * (width * 0.502);
  parts.push({
    geometry: new BoxGeometry(0.45, archHeight * 0.62, length * 0.56),
    matrix: makeMat4(doorX, archHeight * 0.31, z),
    color: 0x1a2128,
    metalness: 0.1
  });
  parts.push({
    geometry: new BoxGeometry(0.65, 0.7, 3.2),
    matrix: makeMat4(doorX + facingSign * 0.15, archHeight * 0.7, z),
    color: 0xffc864,
    metalness: 2.0
  });
  // 后方防爆导流墙
  parts.push({
    geometry: new BoxGeometry(2.2, 5.2, length * 0.72),
    matrix: makeMat4(x - facingSign * (width * 0.65), 2.6, z),
    color: 0x515b64,
    metalness: 0.1
  });
}

/**
 * 完整军用空军基地（严格仅 2 Draw Calls，全部锚定在 y=0 机场盆地平地）：
 * - DC #1：512x1024 高清主跑道
 * - DC #2：平行滑行道 + 联络道 + 东西停机坪 + 6 座弧顶加固机堡 + 球形测控雷达罩 + 4 座储油罐 + 空管指挥塔台 + 双排进近助航灯
 */
function buildAirbaseGroup(
  preset: LightingPresetConfig,
  maxAnisotropy: number,
  structureMat: ShaderMaterial
): { group: Group; runwayMat: ShaderMaterial } {
  const group = new Group();
  const runwayLen = 3200;
  const runwayWidth = 58;

  const runwayTex = createBakedRunwayTexture(maxAnisotropy);
  const asphaltGeo = new PlaneGeometry(runwayWidth, runwayLen);
  asphaltGeo.rotateX(-Math.PI / 2);
  const runwayMat = createTexturedDeckMaterial(runwayTex, preset, 0xffe4aa);
  const asphalt = new Mesh(asphaltGeo, runwayMat);
  asphalt.position.set(0, 0.05, -runwayLen * 0.45);
  group.add(asphalt);

  const parts: StaticGeoPart[] = [];
  const concreteCol = 0x505860;
  const taxiAsphalt = 0x3b424a;

  // 1. 平行滑行道（主跑道东侧 x=+118m）+ 5 条联络道 + 东西机务停机坪
  const addFlatSlab = (x: number, z: number, sx: number, sz: number, col: number, y = 0.025) => {
    const g = new PlaneGeometry(sx, sz);
    g.rotateX(-Math.PI / 2);
    parts.push({ geometry: g, matrix: makeMat4(x, y, z), color: col, metalness: 0.08 });
  };

  addFlatSlab(118, -1440, 24, 3160, taxiAsphalt, 0.025);
  for (const cz of [90, -580, -1380, -2180, -2980]) {
    addFlatSlab(59, cz, 100, 26, taxiAsphalt, 0.022);
  }
  // 东侧主力停机坪 & 西侧战备值班停机坪
  addFlatSlab(205, -240, 145, 420, concreteCol, 0.02);
  addFlatSlab(215, -1040, 165, 580, concreteCol, 0.02);
  addFlatSlab(-128, -560, 118, 360, concreteCol, 0.02);
  addFlatSlab(-64, -560, 82, 26, taxiAsphalt, 0.022);

  // 2. 跑道两侧助航边灯 + 两端入口绿灯 + 双排进近灯（ALSF-2，黄昏/暮色自发光）
  const lampCountSide = 22;
  for (let i = 0; i < lampCountSide; i++) {
    const z = 148 - i * 150;
    const isEnd = i === 0 || i === lampCountSide - 1;
    const col = isEnd ? 0x4cff94 : 0xffe096;
    for (const side of [-1, 1]) {
      parts.push({
        geometry: new BoxGeometry(0.95, 0.65, 0.95),
        matrix: makeMat4(side * (runwayWidth * 0.56), 0.35, z),
        color: col,
        metalness: 2.0
      });
    }
  }
  // 滑行道蓝色边灯
  for (let i = 0; i < 16; i++) {
    const z = 80 - i * 200;
    parts.push({
      geometry: new BoxGeometry(0.7, 0.55, 0.7),
      matrix: makeMat4(132, 0.3, z),
      color: 0x3ea8ff,
      metalness: 2.0
    });
  }
  // 南端（36号跑道进近）与北端（18号跑道进近）双排进近灯架
  for (const endDir of [1, -1]) {
    const startZ = endDir === 1 ? 210 : -3090;
    for (let r = 0; r < 9; r++) {
      const z = startZ + endDir * r * 62;
      const isCrossbar = r === 2 || r === 5;
      const offsets = isCrossbar ? [-26, -16, -8, 0, 8, 16, 26] : [-10, 0, 10];
      const lightCol = r === 0 ? 0xff4c4c : isCrossbar ? 0xffd27a : 0xffffff;
      for (const ox of offsets) {
        parts.push({
          geometry: new BoxGeometry(0.45, 2.2, 0.45),
          matrix: makeMat4(ox, 1.1, z),
          color: 0x454e58,
          metalness: 0.3
        });
        parts.push({
          geometry: new BoxGeometry(1.15, 0.85, 1.15),
          matrix: makeMat4(ox, 2.45, z),
          color: lightCol,
          metalness: 2.0
        });
      }
    }
  }

  // 3. 6 座弧顶加固机堡（HAS）+ 主维护大机库
  pushArchedHangar(parts, 224, -100, -1, 34, 42, 14);
  pushArchedHangar(parts, 224, -188, -1, 34, 42, 14);
  pushArchedHangar(parts, 224, -276, -1, 34, 42, 14);
  pushArchedHangar(parts, 224, -364, -1, 34, 42, 14);
  pushArchedHangar(parts, -148, -480, 1, 36, 44, 14);
  pushArchedHangar(parts, -148, -620, 1, 36, 44, 14);

  // 主维护机库（大跨度机务楼）
  parts.push({
    geometry: new BoxGeometry(52, 16, 86),
    matrix: makeMat4(248, 8, -940),
    color: 0x5c6874,
    metalness: 0.2
  });
  parts.push({
    geometry: new BoxGeometry(54, 2.2, 88),
    matrix: makeMat4(248, 17, -940),
    color: 0x3b4550,
    metalness: 0.25
  });
  parts.push({
    geometry: new BoxGeometry(0.6, 11.5, 58),
    matrix: makeMat4(221.8, 5.75, -940),
    color: 0x1b222a,
    metalness: 0.1
  });

  // 4. 球形测控雷达站（白球雷达罩 + 塔座 + 警示红灯）
  parts.push({
    geometry: new CylinderGeometry(4.6, 6.2, 18, 8),
    matrix: makeMat4(242, 9, -1180),
    color: 0x67727c,
    metalness: 0.2
  });
  parts.push({
    geometry: new IcosahedronGeometry(8.2, 1),
    matrix: makeMat4(242, 23.5, -1180),
    color: 0xe2e8ee,
    metalness: 0.12
  });
  parts.push({
    geometry: new BoxGeometry(1.1, 1.1, 1.1),
    matrix: makeMat4(242, 32.4, -1180),
    color: 0xff3b3b,
    metalness: 2.0
  });

  // 5. 航空煤油储油罐群（4 座大型圆柱油罐 + 防溢堤）
  parts.push({
    geometry: new BoxGeometry(76, 1.8, 86),
    matrix: makeMat4(268, 0.9, -1460),
    color: 0x4c545a,
    metalness: 0.1
  });
  for (const [fx, fz] of [
    [250, -1440],
    [286, -1440],
    [250, -1482],
    [286, -1482]
  ] as const) {
    parts.push({
      geometry: new CylinderGeometry(13.5, 13.5, 13, 12),
      matrix: makeMat4(fx, 7.5, fz),
      color: 0xd0d6dc,
      metalness: 0.28
    });
    parts.push({
      geometry: new CylinderGeometry(11.2, 13.6, 1.6, 12),
      matrix: makeMat4(fx, 14.8, fz),
      color: 0x9aa4ae,
      metalness: 0.35
    });
  }

  // 6. 空管指挥塔台（多层裙楼 + 主塔身 + 反光/微发光指挥玻璃层 + 雷达天线与航障红灯）
  const tx = 152;
  const tz = -520;
  parts.push({
    geometry: new BoxGeometry(28, 7.5, 22),
    matrix: makeMat4(tx + 8, 3.75, tz),
    color: 0x626d78,
    metalness: 0.16
  });
  parts.push({
    geometry: new CylinderGeometry(5.6, 7.2, 27, 8),
    matrix: makeMat4(tx, 13.5, tz),
    color: 0x707b86,
    metalness: 0.18
  });
  // 指挥层外倾玻璃室（暮色微发光）
  parts.push({
    geometry: new CylinderGeometry(9.6, 7.2, 5.4, 8),
    matrix: makeMat4(tx, 29.6, tz),
    color: 0x76b8d8,
    metalness: 2.0
  });
  // 塔顶遮阳帽 + 通讯桅杆 + 红色航障灯
  parts.push({
    geometry: new CylinderGeometry(10.8, 10.2, 1.6, 8),
    matrix: makeMat4(tx, 33.1, tz),
    color: 0x3b444e,
    metalness: 0.3
  });
  parts.push({
    geometry: new CylinderGeometry(0.45, 0.7, 9.5, 6),
    matrix: makeMat4(tx, 38.5, tz),
    color: 0x96a2ae,
    metalness: 0.55
  });
  parts.push({
    geometry: new BoxGeometry(1.25, 1.25, 1.25),
    matrix: makeMat4(tx, 43.8, tz),
    color: 0xff3b3b,
    metalness: 2.0
  });

  const mergedPropsGeo = mergeStaticGeometries(parts, true);
  const propsMesh = new Mesh(mergedPropsGeo, structureMat);
  group.add(propsMesh);

  return { group, runwayMat };
}

/**
 * 在航母右舷甲板添加简化舰载机剪影（提供强烈近距离尺度压迫感）
 */
function pushParkedDeckJet(parts: StaticGeoPart[], x: number, y: number, z: number, yawRad: number): void {
  const col = 0x5c6a78;
  // 机身
  parts.push({
    geometry: new BoxGeometry(1.8, 1.3, 14.5),
    matrix: makeMat4(x, y + 1.1, z, 0, yawRad, 0),
    color: col,
    metalness: 0.25
  });
  // 主翼
  parts.push({
    geometry: new BoxGeometry(11.2, 0.35, 4.2),
    matrix: makeMat4(x, y + 1.0, z, 0, yawRad, 0),
    color: 0x677583,
    metalness: 0.25
  });
  // 双垂尾
  parts.push({
    geometry: new BoxGeometry(3.2, 2.4, 2.2),
    matrix: makeMat4(x - Math.sin(yawRad) * 5.2, y + 2.2, z - Math.cos(yawRad) * 5.2, 0, yawRad, 0),
    color: 0x4b5763,
    metalness: 0.22
  });
}

/**
 * 添加一艘阿利·伯克级风格护航驱逐舰（155m 长，合批进航母舰体 Mesh）
 */
function pushEscortDestroyer(parts: StaticGeoPart[], cx: number, cz: number): void {
  const hullCol = 0x55626f;
  const superCol = 0x63717f;
  const deckCol = 0x38414a;

  // 舰体主段 + 尖削舰艏 + 吃水红线
  parts.push({
    geometry: new BoxGeometry(19, 8.5, 118),
    matrix: makeMat4(cx, 3.6, cz + 6),
    color: hullCol,
    metalness: 0.26
  });
  parts.push({
    geometry: new ConeGeometry(10.5, 38, 4),
    matrix: makeMat4(cx, 4.0, cz - 72, -Math.PI / 2, Math.PI / 4, 0, 1.28, 1.0, 0.62),
    color: hullCol,
    metalness: 0.26
  });
  parts.push({
    geometry: new BoxGeometry(19.4, 1.8, 116),
    matrix: makeMat4(cx, 0.3, cz + 6),
    color: 0x7b2d26,
    metalness: 0.15
  });
  // 舰面甲板与艉部直升机平台
  parts.push({
    geometry: new BoxGeometry(17.5, 0.6, 114),
    matrix: makeMat4(cx, 8.0, cz + 6),
    color: deckCol,
    metalness: 0.12
  });
  // 宙斯盾内倾上层建筑舰桥 + 相控阵雷达板
  parts.push({
    geometry: new BoxGeometry(13.5, 11.5, 42),
    matrix: makeMat4(cx, 13.8, cz - 14),
    color: superCol,
    metalness: 0.24
  });
  parts.push({
    geometry: new BoxGeometry(11.5, 7.5, 28),
    matrix: makeMat4(cx, 11.8, cz + 26),
    color: superCol,
    metalness: 0.24
  });
  // 舰桥玻璃窗（微发光）+ 桅杆 + 顶部红白航标灯
  parts.push({
    geometry: new BoxGeometry(12.2, 1.8, 3.5),
    matrix: makeMat4(cx, 17.6, cz - 33.8),
    color: 0x8ad0ff,
    metalness: 2.0
  });
  parts.push({
    geometry: new CylinderGeometry(0.6, 1.5, 19, 6),
    matrix: makeMat4(cx, 28.5, cz - 16),
    color: 0x7b8896,
    metalness: 0.45
  });
  parts.push({
    geometry: new BoxGeometry(1.4, 1.4, 1.4),
    matrix: makeMat4(cx, 38.6, cz - 16),
    color: 0xff4040,
    metalness: 2.0
  });
  // 舰艏主炮塔
  parts.push({
    geometry: new BoxGeometry(4.2, 3.2, 5.2),
    matrix: makeMat4(cx, 9.6, cz - 52),
    color: 0x6f7c88,
    metalness: 0.35
  });
}

/**
 * 近海航空母舰打击群（2 DC 总计：1 DC 512px 斜角飞行甲板 + 1 DC 航母舰体/舰岛/舰载机/双护航驱逐舰）
 * 航母锚定于 (CARRIER_WORLD_X, SEA_SURFACE_Y, CARRIER_WORLD_Z)，V 形尾迹在海面着色器中零 DC 实时绘制。
 */
function buildCarrierStrikeGroup(
  preset: LightingPresetConfig,
  maxAnisotropy: number,
  structureMat: ShaderMaterial
): { group: Group; deckMat: ShaderMaterial } {
  const group = new Group();
  group.position.set(CARRIER_WORLD_X, SEA_SURFACE_Y, CARRIER_WORLD_Z);

  const deckLen = 332;
  const deckW = 78;
  const deckY = 19.6;

  // DC #1：预烘焙 512x512 斜角飞行甲板
  const deckTex = createBakedCarrierDeckTexture(maxAnisotropy);
  const deckGeo = new PlaneGeometry(deckW, deckLen);
  deckGeo.rotateX(-Math.PI / 2);
  const deckMat = createTexturedDeckMaterial(deckTex, preset, 0xffd27a);
  const deckMesh = new Mesh(deckGeo, deckMat);
  deckMesh.position.set(0, deckY, 0);
  group.add(deckMesh);

  // DC #2：航母外飘钢体舰身 + 右舷舰岛 + 雷达桅杆 + 6 架甲板舰载机 + 引导灯 + 2 艘护航驱逐舰
  const parts: StaticGeoPart[] = [];
  const hullCol = 0x4d5966;
  const darkSteel = 0x343d47;
  const islandCol = 0x63707d;

  // 航母主体下舰壳（长 318m × 宽 44m）+ 水线红漆防污带
  parts.push({
    geometry: new BoxGeometry(44, 15.5, 314),
    matrix: makeMat4(0, 7.6, 2),
    color: hullCol,
    metalness: 0.25
  });
  parts.push({
    geometry: new BoxGeometry(44.6, 2.6, 312),
    matrix: makeMat4(0, 0.8, 2),
    color: 0x7c2c24,
    metalness: 0.14
  });
  // 上部外飘斜角飞行甲板支撑体（托起 78m 宽斜角甲板）
  const flareShape = new Shape();
  flareShape.moveTo(-22, 0);
  flareShape.lineTo(22, 0);
  flareShape.lineTo(39, 10.5);
  flareShape.lineTo(-39, 10.5);
  flareShape.closePath();
  const flareGeo = new ExtrudeGeometry(flareShape, { depth: 326, bevelEnabled: false });
  flareGeo.translate(0, 8.8, -163);
  parts.push({
    geometry: flareGeo,
    color: darkSteel,
    metalness: 0.22
  });

  // 右舷舰岛上层建筑（多层舰桥 + 航海指挥室发光窗 + 相控阵天线 + 桅杆 + 红白航标灯）
  const ix = 30.5;
  const iz = 46;
  parts.push({
    geometry: new BoxGeometry(13.5, 22, 46),
    matrix: makeMat4(ix, deckY + 11, iz),
    color: islandCol,
    metalness: 0.24
  });
  parts.push({
    geometry: new BoxGeometry(10.5, 9, 24),
    matrix: makeMat4(ix, deckY + 26.5, iz - 6),
    color: 0x6e7c8a,
    metalness: 0.28
  });
  // 舰桥观察窗（暖光微亮）
  parts.push({
    geometry: new BoxGeometry(14.1, 2.6, 18),
    matrix: makeMat4(ix, deckY + 18.5, iz - 10),
    color: 0x9bd8ff,
    metalness: 2.0
  });
  // 主雷达桅杆 + 横桁 + 顶红灯
  parts.push({
    geometry: new CylinderGeometry(0.9, 2.2, 24, 6),
    matrix: makeMat4(ix, deckY + 42, iz - 6),
    color: 0x8694a2,
    metalness: 0.5
  });
  parts.push({
    geometry: new BoxGeometry(14, 1.1, 1.4),
    matrix: makeMat4(ix, deckY + 46, iz - 6),
    color: 0x8c9aa8,
    metalness: 0.5
  });
  parts.push({
    geometry: new BoxGeometry(1.8, 1.8, 1.8),
    matrix: makeMat4(ix, deckY + 54.8, iz - 6),
    color: 0xff3b3b,
    metalness: 2.0
  });

  // 甲板边缘引导灯 + 左舷菲涅尔助降光学透镜箱（“肉球”橙绿灯）
  for (let i = 0; i < 12; i++) {
    const lz = -150 + i * 27;
    parts.push({
      geometry: new BoxGeometry(1.1, 0.9, 1.1),
      matrix: makeMat4(-38.2, deckY + 0.5, lz),
      color: i === 11 ? 0xff4545 : 0xffe290,
      metalness: 2.0
    });
    parts.push({
      geometry: new BoxGeometry(1.1, 0.9, 1.1),
      matrix: makeMat4(38.2, deckY + 0.5, lz),
      color: i === 11 ? 0xff4545 : 0xffe290,
      metalness: 2.0
    });
  }
  // 菲涅尔光学助降灯组（左舷中后部）
  parts.push({
    geometry: new BoxGeometry(4.5, 2.2, 1.4),
    matrix: makeMat4(-39.2, deckY + 2.2, 62),
    color: 0x38ff8c,
    metalness: 2.0
  });
  parts.push({
    geometry: new BoxGeometry(1.8, 1.8, 1.6),
    matrix: makeMat4(-39.2, deckY + 2.2, 61.5),
    color: 0xff9824,
    metalness: 2.0
  });

  // 6 架甲板停放舰载机轮廓（右舷前部与舰艉）
  pushParkedDeckJet(parts, 26, deckY, -108, -0.45);
  pushParkedDeckJet(parts, 28, deckY, -78, -0.5);
  pushParkedDeckJet(parts, 28, deckY, -46, -0.42);
  pushParkedDeckJet(parts, 26, deckY, -14, -0.38);
  pushParkedDeckJet(parts, 24, deckY, 108, 0.55);
  pushParkedDeckJet(parts, 22, deckY, 134, 0.48);

  // 2 艘护航驱逐舰（合批在同一个舰体 Mesh 中，零额外 DC）
  pushEscortDestroyer(parts, ESCORT_1_WORLD_X - CARRIER_WORLD_X, ESCORT_1_WORLD_Z - CARRIER_WORLD_Z);
  pushEscortDestroyer(parts, ESCORT_2_WORLD_X - CARRIER_WORLD_X, ESCORT_2_WORLD_Z - CARRIER_WORLD_Z);

  const hullMesh = new Mesh(mergeStaticGeometries(parts, true), structureMat);
  group.add(hullMesh);

  return { group, deckMat };
}

/**
 * 战区标志性地标合批网格（仅 1 DC）：
 * 1. 跨海湾双塔斜拉大桥（总跨 1800m，桥面高 52m 可低空穿桥底，两座 182m A 型主塔 + 斜拉索 + 桥面路灯 + 塔顶红航标）
 * 2. 西山山顶远程预警雷达站（严格按 sampleVisualTerrainHeight 贴地并向下延伸深基座防止斜坡浮空）
 */
function buildRegionalLandmarksMesh(structureMat: ShaderMaterial): Mesh {
  const parts: StaticGeoPart[] = [];

  // ==================== 1. 跨湾双塔斜拉大桥 ====================
  const spanLen = BRIDGE_EAST_X - BRIDGE_WEST_X; // 1800m
  const midX = (BRIDGE_WEST_X + BRIDGE_EAST_X) * 0.5;
  const bz = BRIDGE_WORLD_Z;
  const deckY = 52;
  const towerH = 186;
  const pylonXs = [BRIDGE_WEST_X + spanLen * 0.28, BRIDGE_WEST_X + spanLen * 0.72];

  // 主钢箱梁桥面 + 中央护栏
  parts.push({
    geometry: new BoxGeometry(spanLen + 140, 4.4, 24),
    matrix: makeMat4(midX, deckY, bz),
    color: 0x525c66,
    metalness: 0.32
  });
  parts.push({
    geometry: new BoxGeometry(spanLen + 140, 1.4, 2.0),
    matrix: makeMat4(midX, deckY + 2.8, bz),
    color: 0x8c96a0,
    metalness: 0.2
  });

  // 引桥桥墩（深入海底/陆地 -40m 保证零浮空）
  for (const pierX of [BRIDGE_WEST_X + 70, BRIDGE_WEST_X + 260, BRIDGE_EAST_X - 260, BRIDGE_EAST_X - 70]) {
    parts.push({
      geometry: new BoxGeometry(11, deckY + 42, 16),
      matrix: makeMat4(pierX, (deckY - 42) * 0.5, bz),
      color: 0x6c757e,
      metalness: 0.14
    });
  }

  // 两座 186m 宏伟双腿斜拉桥主塔 + 横梁 + 扇形斜拉钢缆 + 塔顶红色航障灯
  for (const px of pylonXs) {
    for (const sideZ of [-12, 12]) {
      parts.push({
        geometry: new BoxGeometry(10, towerH + 40, 7.5),
        matrix: makeMat4(px, (towerH - 40) * 0.5, bz + sideZ),
        color: 0xc8d0d8,
        metalness: 0.22
      });
    }
    // 上下塔身横梁
    for (const beamY of [deckY - 6, 128, towerH - 8]) {
      parts.push({
        geometry: new BoxGeometry(9.5, 6.2, 26),
        matrix: makeMat4(px, beamY, bz),
        color: 0xb6c0ca,
        metalness: 0.22
      });
    }
    // 塔顶双航障红灯
    for (const sideZ of [-12, 12]) {
      parts.push({
        geometry: new BoxGeometry(2.6, 2.6, 2.6),
        matrix: makeMat4(px, towerH + 2.0, bz + sideZ),
        color: 0xff3636,
        metalness: 2.0
      });
    }

    // 扇形斜拉索（左右各 5 对）
    for (const dir of [-1, 1]) {
      for (let c = 1; c <= 5; c++) {
        const anchorX = px + dir * (c * 72);
        const topY = towerH - 12 - (5 - c) * 11;
        const dx = anchorX - px;
        const dy = deckY - topY;
        const len = Math.hypot(dx, dy);
        const angleZ = Math.atan2(dy, dx);
        for (const sideZ of [-11, 11]) {
          parts.push({
            geometry: new BoxGeometry(len, 0.95, 0.95),
            matrix: makeMat4((px + anchorX) * 0.5, (topY + deckY) * 0.5, bz + sideZ, 0, 0, angleZ),
            color: 0xd0d8e0,
            metalness: 0.55
          });
        }
      }
    }
  }

  // 桥面暖黄路灯列（黄昏/暮色拉满地平线纵深）
  for (let lx = BRIDGE_WEST_X + 60; lx <= BRIDGE_EAST_X - 60; lx += 120) {
    parts.push({
      geometry: new BoxGeometry(2.0, 1.5, 2.0),
      matrix: makeMat4(lx, deckY + 6.8, bz),
      color: 0xffcf78,
      metalness: 2.0
    });
  }

  // ==================== 2. 山顶远程预警雷达站 ====================
  const rx = SUMMIT_RADAR_X;
  const rz = SUMMIT_RADAR_Z;
  const ry = sampleVisualTerrainHeight(rx, rz);

  // 深嵌山体的混凝土台基（向下延伸 34m，彻底杜绝山脊斜坡悬空）
  parts.push({
    geometry: new BoxGeometry(66, 36, 54),
    matrix: makeMat4(rx, ry - 16, rz),
    color: 0x5c646c,
    metalness: 0.14
  });
  // 双巨型白色球形远程相控阵雷达罩
  parts.push({
    geometry: new CylinderGeometry(8.5, 10.5, 14, 8),
    matrix: makeMat4(rx - 15, ry + 9, rz),
    color: 0x6f7882,
    metalness: 0.2
  });
  parts.push({
    geometry: new IcosahedronGeometry(14.5, 1),
    matrix: makeMat4(rx - 15, ry + 24, rz),
    color: 0xe6ecf2,
    metalness: 0.14
  });
  parts.push({
    geometry: new CylinderGeometry(6.5, 8.2, 11, 8),
    matrix: makeMat4(rx + 18, ry + 7.5, rz - 8),
    color: 0x6f7882,
    metalness: 0.2
  });
  parts.push({
    geometry: new IcosahedronGeometry(10.5, 1),
    matrix: makeMat4(rx + 18, ry + 19, rz - 8),
    color: 0xdce4ec,
    metalness: 0.14
  });
  // 高耸山顶通讯铁塔 + 红航标灯
  parts.push({
    geometry: new CylinderGeometry(1.0, 2.6, 46, 6),
    matrix: makeMat4(rx + 12, ry + 25, rz + 16),
    color: 0xc4483c,
    metalness: 0.32
  });
  parts.push({
    geometry: new BoxGeometry(3.2, 3.2, 3.2),
    matrix: makeMat4(rx + 12, ry + 49.5, rz + 16),
    color: 0xff3636,
    metalness: 2.0
  });

  const geo = mergeStaticGeometries(parts, true);
  return new Mesh(geo, structureMat);
}

/**
 * 1 DC InstancedMesh 贴地针叶林带与山脚参照物：
 * 严格按 sampleVisualTerrainHeight 贴地、自动避开机场盆地与海域，提供极佳低空高速参照感。
 */
function buildGroundedForestMesh(
  structureMat: ShaderMaterial,
  maxInstances = 260
): { mesh: InstancedMesh; actualCount: number } {
  // 单簇三层针叶树合批几何（仅 18 个三角形/簇，视觉丰满度高）
  const treeParts: StaticGeoPart[] = [
    {
      geometry: new CylinderGeometry(1.1, 1.5, 8, 5),
      matrix: makeMat4(0, 4, 0),
      color: 0x3b2d24,
      metalness: 0.05
    },
    {
      geometry: new ConeGeometry(7.2, 14, 5),
      matrix: makeMat4(0, 12, 0),
      color: 0x1e3828,
      metalness: 0.04
    },
    {
      geometry: new ConeGeometry(5.6, 12, 5),
      matrix: makeMat4(0, 18.5, 0),
      color: 0x244230,
      metalness: 0.04
    },
    {
      geometry: new ConeGeometry(3.8, 9, 5),
      matrix: makeMat4(0, 24, 0),
      color: 0x2c4d38,
      metalness: 0.04
    }
  ];
  const treeGeo = mergeStaticGeometries(treeParts, true);
  const inst = new InstancedMesh(treeGeo, structureMat, maxInstances);
  inst.frustumCulled = false;

  let seed = 48271;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  let placed = 0;
  let attempts = 0;
  const m = new Matrix4();
  const pos = new Vector3();
  const quat = new Quaternion();
  const scl = new Vector3();
  const up = new Vector3(0, 1, 0);

  while (placed < maxInstances && attempts < maxInstances * 16) {
    attempts++;
    // 分布在机场盆地外沿、西山山脚与北山峡谷入口（-8500..+2400, -13500..+3500）
    const wx = -7800 + rand() * 10200;
    const wz = -13200 + rand() * 16400;

    // 严格避开机场盆地与起降净空区
    if (wx > -1260 && wx < 1340 && wz > -4100 && wz < 1200) continue;
    // 严格避开海域及桥位
    if (wx > sampleCoastlineX(wz) - 140) continue;
    // 避开山顶雷达站
    if (Math.hypot(wx - SUMMIT_RADAR_X, wz - SUMMIT_RADAR_Z) < 160) continue;

    const h = sampleVisualTerrainHeight(wx, wz);
    if (h < 14 || h > 740) continue;

    // 陡崖不种树，防止穿模
    const hx = Math.abs(sampleVisualTerrainHeight(wx + 40, wz) - h) / 40;
    const hz = Math.abs(sampleVisualTerrainHeight(wx, wz + 40) - h) / 40;
    if (Math.hypot(hx, hz) > 0.48) continue;

    const scaleXZ = 1.4 + rand() * 1.9;
    const scaleY = 1.3 + rand() * 1.7;
    pos.set(wx, h - 2.2, wz);
    quat.setFromAxisAngle(up, rand() * Math.PI * 2);
    scl.set(scaleXZ, scaleY, scaleXZ);
    m.compose(pos, quat, scl);
    inst.setMatrixAt(placed, m);
    placed++;
  }

  inst.count = placed;
  inst.instanceMatrix.needsUpdate = true;
  return { mesh: inst, actualCount: placed };
}

/**
 * 构建完整世界地标生态群（总计 6 DC）：
 * - 军用空军基地（2 DC：主跑道 + 滑行道/机堡/雷达罩/油罐/塔台/进近灯）
 * - 近海航母打击群（2 DC：斜角飞行甲板 + 航母舰体/舰岛/舰载机/双护航舰）
 * - 战区标志性地标（1 DC：跨湾双塔斜拉大桥 + 山顶预警雷达站）
 * - 贴地针叶林带（1 DC：InstancedMesh）
 */
export function createWorldLandmarksRig(
  preset: LightingPresetConfig,
  maxAnisotropy = 4,
  maxForestInstances = 260
): WorldLandmarksRig {
  const root = new Group();
  const structureMat = createWorldStructureMaterial(preset, false);

  const { group: airbaseGroup, runwayMat } = buildAirbaseGroup(preset, maxAnisotropy, structureMat);
  root.add(airbaseGroup);

  const { group: carrierGroup, deckMat } = buildCarrierStrikeGroup(preset, maxAnisotropy, structureMat);
  root.add(carrierGroup);

  const landmarksMesh = buildRegionalLandmarksMesh(structureMat);
  root.add(landmarksMesh);

  const { mesh: forestMesh, actualCount } = buildGroundedForestMesh(structureMat, maxForestInstances);
  root.add(forestMesh);

  return {
    root,
    airbaseGroup,
    carrierGroup,
    landmarksMesh,
    forestMesh,
    maxForestInstances: actualCount,
    structureMaterials: [structureMat],
    deckMaterials: [runwayMat, deckMat]
  };
}

/**
 * 128x128 体积积云软边云团纹理（多团重叠柔和 Alpha，供 3D 交叉体积云几何使用）
 */
function createVolumetricCloudPuffTexture(): CanvasTexture | null {
  const pair = makeCanvas(128, 128);
  if (!pair) return null;
  const [canvas, ctx] = pair;

  ctx.clearRect(0, 0, 128, 128);
  const puffs = [
    { x: 64, y: 70, r: 42, a: 0.45 },
    { x: 42, y: 66, r: 34, a: 0.52 },
    { x: 86, y: 65, r: 35, a: 0.52 },
    { x: 64, y: 48, r: 37, a: 0.68 },
    { x: 46, y: 52, r: 28, a: 0.58 },
    { x: 82, y: 51, r: 28, a: 0.58 }
  ];
  for (const p of puffs) {
    const g = ctx.createRadialGradient(p.x, p.y - p.r * 0.14, 3, p.x, p.y, p.r);
    g.addColorStop(0, `rgba(255, 255, 255, ${p.a})`);
    g.addColorStop(0.55, `rgba(240, 246, 255, ${(p.a * 0.52).toFixed(3)})`);
    g.addColorStop(1, 'rgba(220, 232, 245, 0)');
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
 * 构建 3D 交叉立体云团几何（6 张不同仰角与方位角交错的曲面云片合批，彻底告别平放纸片感！）
 */
function createVolumetricCloudClusterGeo(): BufferGeometry {
  const parts: StaticGeoPart[] = [];
  const specs = [
    { x: 0, y: 0.12, z: 0, rx: -Math.PI / 2, ry: 0, rz: 0, sx: 1.0, sy: 0.85 },
    { x: 0, y: 0.24, z: 0, rx: 0.18, ry: 0.0, rz: 0, sx: 0.96, sy: 0.42 },
    { x: 0, y: 0.22, z: 0, rx: -0.16, ry: Math.PI / 3, rz: 0, sx: 0.92, sy: 0.40 },
    { x: 0, y: 0.22, z: 0, rx: 0.16, ry: -Math.PI / 3, rz: 0, sx: 0.92, sy: 0.40 },
    { x: 0.24, y: 0.34, z: -0.14, rx: -0.35, ry: 0.6, rz: 0, sx: 0.64, sy: 0.34 },
    { x: -0.22, y: 0.32, z: 0.16, rx: 0.35, ry: -0.7, rz: 0, sx: 0.62, sy: 0.32 }
  ];
  for (const sp of specs) {
    const g = new PlaneGeometry(sp.sx, sp.sy);
    parts.push({
      geometry: g,
      matrix: makeMat4(sp.x, sp.y, sp.z, sp.rx, sp.ry, sp.rz),
      color: 0xffffff,
      metalness: 0.0
    });
  }
  return mergeStaticGeometries(parts, true);
}

/**
 * 1 DC 立体分层体积云海（InstancedMesh + 受 uSunDir 驱动的亮白/金橙顶面与冷蓝灰暗底）
 */
export function createVolumetricCloudSea(
  preset: LightingPresetConfig,
  maxInstances = 24
): VolumetricCloudRig {
  const wrapSizeM = 18000;
  const cloudTex = createVolumetricCloudPuffTexture();
  const geo = createVolumetricCloudClusterGeo();

  const uniforms: VolumetricCloudUniforms = {
    uMap: { value: cloudTex },
    uSunDir: { value: preset.sunDir.clone() },
    uCloudTop: { value: preset.cloudTop.clone() },
    uCloudBottom: { value: preset.cloudBottom.clone() },
    uHorizonColor: { value: preset.lowHorizon.clone() },
    uFogDensity: { value: preset.fogDensityBase }
  };

  const mat = new ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
    vertexShader: `
      varying vec2 vUv;
      varying float vLocalHeight;
      varying float vViewDist;
      varying float vSunForward;
      uniform vec3 uSunDir;
      void main() {
        vUv = uv;
        vLocalHeight = clamp((position.y + 0.12) * 1.9, 0.0, 1.0);
        vec4 worldPos = modelMatrix * instanceMatrix * vec4(position, 1.0);
        vec3 toVert = worldPos.xyz - cameraPosition;
        vViewDist = length(toVert);
        vec3 viewDir = toVert / max(vViewDist, 0.001);
        vSunForward = max(dot(viewDir, normalize(uSunDir)), 0.0);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform vec3 uCloudTop;
      uniform vec3 uCloudBottom;
      uniform vec3 uHorizonColor;
      uniform float uFogDensity;
      varying vec2 vUv;
      varying float vLocalHeight;
      varying float vViewDist;
      varying float vSunForward;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec4 tex = texture2D(uMap, vUv);
        float a = tex.a * 0.72;
        if (a < 0.04) discard;

        // 顶部向阳亮色 + 底部冷蓝灰阴影 + 逆光银边/金边前向散射
        float topFactor = clamp(vLocalHeight * 0.65 + (1.0 - vUv.y) * 0.35, 0.0, 1.0);
        vec3 col = mix(uCloudBottom, uCloudTop, smoothstep(0.15, 0.88, topFactor));
        float silverEdge = vSunForward * vSunForward * vSunForward * (1.0 - a) * 0.55;
        col += uCloudTop * silverEdge;

        float fd = uFogDensity * vViewDist;
        float fogMix = clamp(1.0 - 1.0 / (1.0 + fd * (1.0 + 0.45 * fd)), 0.0, 1.0);
        float distFade = 1.0 - smoothstep(7200.0, 11800.0, vViewDist);
        col = mix(col, uHorizonColor, fogMix * 0.75);
        col = acesToneMap(col * 1.02);

        float finalA = a * distFade;
        if (finalA < 0.02) discard;
        gl_FragColor = vec4(col, finalA);
        #include <colorspace_fragment>
      }
    `
  });

  const mesh = new InstancedMesh(geo, mat, maxInstances);
  const m = new Matrix4();
  const pos = new Vector3();
  const quat = new Quaternion();
  const scl = new Vector3();
  const up = new Vector3(0, 1, 0);

  let seed = 202607;
  for (let i = 0; i < maxInstances; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const fx = (seed % 1000) / 1000 - 0.5;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const fz = (seed % 1000) / 1000 - 0.5;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const fy = (seed % 1000) / 1000;
    const width = 620 + ((seed >>> 12) % 640);
    const height = 220 + ((seed >>> 18) % 210);
    const depth = width * (0.72 + ((seed >>> 22) % 36) / 100);

    // 分布在 1550m ~ 3850m 分层云海带，巡航高度 3000m 可享受平视与穿云纵深
    pos.set(fx * wrapSizeM, 1550 + fy * 2300, fz * wrapSizeM);
    quat.setFromAxisAngle(up, ((seed >>> 6) % 360) * (Math.PI / 180));
    scl.set(width, height, depth);
    m.compose(pos, quat, scl);
    mesh.setMatrixAt(i, m);
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.frustumCulled = false;

  return { mesh, uniforms, maxInstances, wrapSizeM };
}
