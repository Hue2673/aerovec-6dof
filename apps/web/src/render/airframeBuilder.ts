import {
  AdditiveBlending,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  DoubleSide,
  ExtrudeGeometry,
  Group,
  Matrix3,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  Quaternion,
  RepeatWrapping,
  SRGBColorSpace,
  ShaderMaterial,
  Shape,
  Vector3,
  type ExtrudeGeometryOptions
} from 'three';
import type { AirframeKind } from '../scenarios/scenarioCatalog.js';

export interface StaticGeoPart {
  readonly geometry: BufferGeometry;
  readonly matrix?: Matrix4;
  readonly color: number;
  /** 0 = 哑光涂装, 1 = 金属高光(钛合金/铝蒙皮) */
  readonly metalness?: number;
}

export interface AfterburnerPlumeUniforms {
  uTime: { value: number };
  uIntensity: { value: number };
  uAfterburner: { value: number };
  [uniform: string]: { value: unknown };
}

export interface NozzleRig {
  readonly pivot: Group;
  readonly plumeMesh: Mesh;
  readonly plumeUniforms: AfterburnerPlumeUniforms;
  readonly cantRollRad: number;
}

export interface FighterRig {
  readonly root: Group;
  readonly kind: AirframeKind;
  readonly airframeMat: ShaderMaterial;
  readonly canopyMat: ShaderMaterial;
  readonly canopyMesh: Mesh;
  readonly cockpitFrame: Mesh;
  readonly elevators: Group;
  readonly leftAileron: Group;
  readonly rightAileron: Group;
  readonly rudders: Group[];
  readonly nozzles: NozzleRig[];
  readonly gearGroup: Group;
  readonly hardpointAnchors: Vector3[];
  readonly wingtipAnchors: readonly [Vector3, Vector3];
  readonly staticMeshCount: number;
}

const _normalMat = new Matrix3();
const _vPos = new Vector3();
const _vNorm = new Vector3();
const _tmpColor = new Color();
const _quat = new Quaternion();
const _scl = new Vector3(1, 1, 1);

/**
 * 零依赖静态几何合批器：
 * 将多个零件几何体应用变换并烘焙顶点色与金属度提示（color.a 通过第四通道/独立属性传递）
 * 合并为单个 BufferGeometry，彻底消除静态机身碎裂 Draw Calls，并释放临时源几何体。
 */
export function mergeStaticGeometries(parts: readonly StaticGeoPart[], disposeInputs = true): BufferGeometry {
  const expanded: {
    geo: BufferGeometry;
    owned: boolean;
    matrix?: Matrix4;
    color: number;
    metalness: number;
    count: number;
  }[] = [];

  let totalVerts = 0;
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i]!;
    const src = p.geometry;
    const isIndexed = src.index !== null;
    const geo = isIndexed ? src.toNonIndexed() : src;
    if (!geo.getAttribute('normal')) {
      geo.computeVertexNormals();
    }
    const posAttr = geo.getAttribute('position');
    if (!posAttr || posAttr.count === 0) {
      if (isIndexed) geo.dispose();
      if (disposeInputs) src.dispose();
      continue;
    }
    expanded.push({
      geo,
      owned: isIndexed,
      matrix: p.matrix,
      color: p.color,
      metalness: p.metalness ?? 0.18,
      count: posAttr.count
    });
    totalVerts += posAttr.count;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 4); // rgb = 线性表面基色, a = 金属度/高光强度提示

  let offset = 0;
  for (let i = 0; i < expanded.length; i++) {
    const item = expanded[i]!;
    const pos = item.geo.getAttribute('position');
    const norm = item.geo.getAttribute('normal');
    const uv = item.geo.getAttribute('uv');
    const hasMat = Boolean(item.matrix);
    if (hasMat && item.matrix) {
      _normalMat.getNormalMatrix(item.matrix);
    }
    _tmpColor.setHex(item.color);
    const cr = _tmpColor.r;
    const cg = _tmpColor.g;
    const cb = _tmpColor.b;
    const metal = item.metalness;

    for (let v = 0; v < item.count; v++) {
      _vPos.set(pos.getX(v), pos.getY(v), pos.getZ(v));
      if (hasMat && item.matrix) {
        _vPos.applyMatrix4(item.matrix);
      }
      const p3 = (offset + v) * 3;
      positions[p3] = _vPos.x;
      positions[p3 + 1] = _vPos.y;
      positions[p3 + 2] = _vPos.z;

      if (norm) {
        _vNorm.set(norm.getX(v), norm.getY(v), norm.getZ(v));
        if (hasMat) {
          _vNorm.applyMatrix3(_normalMat).normalize();
        }
      } else {
        _vNorm.set(0, 1, 0);
      }
      normals[p3] = _vNorm.x;
      normals[p3 + 1] = _vNorm.y;
      normals[p3 + 2] = _vNorm.z;

      const u2 = (offset + v) * 2;
      if (uv) {
        uvs[u2] = uv.getX(v);
        uvs[u2 + 1] = uv.getY(v);
      } else {
        uvs[u2] = _vPos.x * 0.25 + 0.5;
        uvs[u2 + 1] = _vPos.z * 0.25 + 0.5;
      }

      // 基于法线 Y 烘焙微弱顶部/底部环境遮蔽与机身上下分层，强化军工立体轮廓
      const ao = 0.88 + 0.12 * (_vNorm.y * 0.5 + 0.5);
      const c4 = (offset + v) * 4;
      colors[c4] = cr * ao;
      colors[c4 + 1] = cg * ao;
      colors[c4 + 2] = cb * ao;
      colors[c4 + 3] = metal;
    }

    offset += item.count;
    if (item.owned) item.geo.dispose();
  }

  if (disposeInputs) {
    for (let i = 0; i < parts.length; i++) {
      parts[i]!.geometry.dispose();
    }
  }

  const merged = new BufferGeometry();
  merged.setAttribute('position', new BufferAttribute(positions, 3));
  merged.setAttribute('normal', new BufferAttribute(normals, 3));
  merged.setAttribute('uv', new BufferAttribute(uvs, 2));
  merged.setAttribute('aColorMetal', new BufferAttribute(colors, 4));
  merged.computeBoundingSphere();
  return merged;
}

function makeTransform(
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
  _vPos.set(x, y, z);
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
  return m.compose(_vPos, _quat, _scl);
}

interface FuselageStation {
  readonly z: number;
  readonly rx: number;
  readonly ryTop: number;
  readonly ryBot: number;
  readonly yOffset: number;
  /** 横截面方形度（2.0 = 椭圆, 2.8~3.6 = 带肩部棱线的战机机身截面） */
  readonly power?: number;
}

/**
 * 构建流线多截面放样机身（彻底取代生硬圆柱+圆锥拼接）
 */
function createLoftedFuselage(stations: readonly FuselageStation[], radialSegs = 16): BufferGeometry {
  const ringCount = stations.length;
  const stride = radialSegs + 1;
  const vertCount = ringCount * stride;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  for (let s = 0; s < ringCount; s++) {
    const st = stations[s]!;
    const vCoord = s / Math.max(1, ringCount - 1);
    const p = st.power ?? 2.2;
    const invP = 2 / p;
    for (let r = 0; r <= radialSegs; r++) {
      const uCoord = r / radialSegs;
      const ang = uCoord * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const sx = Math.sign(ca) * Math.pow(Math.abs(ca), invP);
      const sy = Math.sign(sa) * Math.pow(Math.abs(sa), invP);
      const ry = sy >= 0 ? st.ryTop : st.ryBot;
      const idx = s * stride + r;
      positions[idx * 3] = sx * st.rx;
      positions[idx * 3 + 1] = sy * ry + st.yOffset;
      positions[idx * 3 + 2] = st.z;
      uvs[idx * 2] = uCoord * 2.0;
      uvs[idx * 2 + 1] = vCoord * 3.0;
    }
  }

  const indices: number[] = [];
  for (let s = 0; s < ringCount - 1; s++) {
    for (let r = 0; r < radialSegs; r++) {
      const a = s * stride + r;
      const b = a + 1;
      const c = (s + 1) * stride + r;
      const d = c + 1;
      indices.push(a, b, c);
      indices.push(b, d, c);
    }
  }

  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(positions, 3));
  geo.setAttribute('uv', new BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * 构建带真实翼型厚度渐变（翼根厚、翼梢薄、锐利前缘/后缘）的后掠梯形翼面或尾翼
 */
function createTaperedSweptWing(opts: {
  rootX: number;
  tipX: number;
  rootLeadZ: number;
  rootTrailZ: number;
  tipLeadZ: number;
  tipTrailZ: number;
  rootY: number;
  tipY: number;
  rootThick: number;
  tipThick: number;
  side: 1 | -1;
}): BufferGeometry {
  const {
    rootX,
    tipX,
    rootLeadZ,
    rootTrailZ,
    tipLeadZ,
    tipTrailZ,
    rootY,
    tipY,
    rootThick,
    tipThick,
    side
  } = opts;

  // 6 点翼型切面（前缘 -> 上前 -> 上后 -> 后缘 -> 下后 -> 下前）
  const airfoilProfile: readonly [number, number][] = [
    [0.0, 0.0],
    [0.28, 0.56],
    [0.68, 0.36],
    [1.0, 0.0],
    [0.68, -0.26],
    [0.28, -0.44]
  ];

  const makeRing = (
    x: number,
    y: number,
    leadZ: number,
    trailZ: number,
    thick: number
  ): [number, number, number][] => {
    const chord = trailZ - leadZ;
    return airfoilProfile.map(([cFrac, tFrac]) => [x * side, y + tFrac * thick, leadZ + cFrac * chord]);
  };

  const rootRing = makeRing(rootX, rootY, rootLeadZ, rootTrailZ, rootThick);
  const tipRing = makeRing(tipX, tipY, tipLeadZ, tipTrailZ, tipThick);
  const n = airfoilProfile.length;

  const verts: number[] = [];
  const uvs: number[] = [];
  const pushTri = (
    a: readonly [number, number, number],
    b: readonly [number, number, number],
    c: readonly [number, number, number]
  ) => {
    if (side === 1) {
      verts.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      uvs.push(a[0] * 0.22, a[2] * 0.22, b[0] * 0.22, b[2] * 0.22, c[0] * 0.22, c[2] * 0.22);
    } else {
      verts.push(a[0], a[1], a[2], c[0], c[1], c[2], b[0], b[1], b[2]);
      uvs.push(a[0] * 0.22, a[2] * 0.22, c[0] * 0.22, c[2] * 0.22, b[0] * 0.22, b[2] * 0.22);
    }
  };

  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const r0 = rootRing[i]!;
    const r1 = rootRing[j]!;
    const t0 = tipRing[i]!;
    const t1 = tipRing[j]!;
    pushTri(r0, r1, t1);
    pushTri(r0, t1, t0);
  }

  // 翼梢封口
  const tipCenter: [number, number, number] = [
    tipX * side,
    tipY,
    (tipLeadZ + tipTrailZ) * 0.5
  ];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    pushTri(tipCenter, tipRing[i]!, tipRing[j]!);
  }

  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(new Float32Array(verts), 3));
  geo.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}

/**
 * 构建后掠垂尾 / 腹鳍（立面带真实后掠角与翼型厚度，彻底告别直角门板）
 */
function createSweptVerticalFin(opts: {
  height: number;
  rootLeadZ: number;
  rootTrailZ: number;
  tipLeadZ: number;
  tipTrailZ: number;
  rootThick: number;
  tipThick: number;
}): BufferGeometry {
  const { height, rootLeadZ, rootTrailZ, tipLeadZ, tipTrailZ, rootThick, tipThick } = opts;
  const profile: readonly [number, number][] = [
    [0.0, 0.0],
    [0.3, 0.5],
    [0.75, 0.35],
    [1.0, 0.0],
    [0.75, -0.35],
    [0.3, -0.5]
  ];
  const mk = (y: number, lZ: number, tZ: number, th: number): [number, number, number][] => {
    const chord = tZ - lZ;
    return profile.map(([c, t]) => [t * th, y, lZ + c * chord]);
  };
  const r0 = mk(0, rootLeadZ, rootTrailZ, rootThick);
  const r1 = mk(height, tipLeadZ, tipTrailZ, tipThick);
  const n = profile.length;
  const verts: number[] = [];
  const uvs: number[] = [];
  const push = (
    a: readonly [number, number, number],
    b: readonly [number, number, number],
    c: readonly [number, number, number]
  ) => {
    verts.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    uvs.push(a[2] * 0.3, a[1] * 0.3, b[2] * 0.3, b[1] * 0.3, c[2] * 0.3, c[1] * 0.3);
  };
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    push(r0[i]!, r1[i]!, r1[j]!);
    push(r0[i]!, r1[j]!, r0[j]!);
  }
  const topC: [number, number, number] = [0, height, (tipLeadZ + tipTrailZ) * 0.5];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    push(topC, r1[j]!, r1[i]!);
  }
  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(new Float32Array(verts), 3));
  geo.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}

/**
 * 构建气泡流线型座舱盖几何体
 */
function createBubbleCanopyGeo(rx: number, ry: number, length: number): BufferGeometry {
  const stations: FuselageStation[] = [
    { z: -length * 0.5, rx: 0.04 * rx, ryTop: 0.05 * ry, ryBot: 0.02 * ry, yOffset: -0.08 * ry, power: 2.0 },
    { z: -length * 0.34, rx: 0.68 * rx, ryTop: 0.68 * ry, ryBot: 0.14 * ry, yOffset: 0.02 * ry, power: 2.1 },
    { z: -length * 0.1, rx: 0.98 * rx, ryTop: 1.0 * ry, ryBot: 0.18 * ry, yOffset: 0.05 * ry, power: 2.1 },
    { z: length * 0.16, rx: 0.96 * rx, ryTop: 0.96 * ry, ryBot: 0.16 * ry, yOffset: 0.03 * ry, power: 2.1 },
    { z: length * 0.38, rx: 0.66 * rx, ryTop: 0.56 * ry, ryBot: 0.1 * ry, yOffset: -0.02 * ry, power: 2.0 },
    { z: length * 0.5, rx: 0.16 * rx, ryTop: 0.12 * ry, ryBot: 0.04 * ry, yOffset: -0.06 * ry, power: 2.0 }
  ];
  return createLoftedFuselage(stations, 14);
}

/**
 * 256x256 军工蒙皮面板细节纹理（细铆钉线 + 检修口盖 + 褪色做旧污迹，供单 Pass 着色器叠加）
 */
export function createAirframePanelTexture(kind: AirframeKind): CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  // 基准中性亮灰（与顶点色相乘，不破坏分色同时提供精细金属蒙皮褪色层次）
  ctx.fillStyle = '#e5e9ee';
  ctx.fillRect(0, 0, 256, 256);

  // 蒙皮面板色差块（模拟真实空军服役机蒙皮褪色与重涂补丁）
  let seed = kind === 'f16' ? 104729 : kind === 'fa18_harv' ? 224737 : 350377;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < 36; i++) {
    const x = Math.floor(nextRand() * 8) * 32;
    const y = Math.floor(nextRand() * 8) * 32;
    const w = (1 + Math.floor(nextRand() * 3)) * 32;
    const h = (1 + Math.floor(nextRand() * 2)) * 32;
    const shade = 212 + Math.floor(nextRand() * 34);
    ctx.fillStyle = `rgb(${shade}, ${shade + 3}, ${shade + 6})`;
    ctx.fillRect(x, y, w, h);
  }

  // Su-35 专属低可视碎裂迷彩暗块叠加
  if (kind === 'su35') {
    ctx.fillStyle = 'rgba(130, 152, 174, 0.28)';
    ctx.beginPath();
    ctx.moveTo(0, 24);
    ctx.lineTo(118, 0);
    ctx.lineTo(156, 94);
    ctx.lineTo(42, 138);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = 'rgba(92, 114, 134, 0.26)';
    ctx.beginPath();
    ctx.moveTo(132, 112);
    ctx.lineTo(256, 78);
    ctx.lineTo(256, 204);
    ctx.lineTo(112, 232);
    ctx.closePath();
    ctx.fill();
  }

  // 气动方向气流渍（Oil streaking）
  for (let i = 0; i < 24; i++) {
    const x = Math.floor(nextRand() * 256);
    const y = Math.floor(nextRand() * 256);
    const len = 18 + Math.floor(nextRand() * 48);
    const g = ctx.createLinearGradient(x, y, x, y + len);
    g.addColorStop(0, 'rgba(34, 42, 52, 0.16)');
    g.addColorStop(1, 'rgba(34, 42, 52, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(x, y, 2, len);
  }

  // 精细蒙皮拼缝线与检修口盖
  ctx.strokeStyle = 'rgba(26, 34, 44, 0.34)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let p = 32; p < 256; p += 32) {
    ctx.moveTo(p + 0.5, 0);
    ctx.lineTo(p + 0.5, 256);
    ctx.moveTo(0, p + 0.5);
    ctx.lineTo(256, p + 0.5);
  }
  ctx.stroke();

  // 高光侧缝边（微浮雕面板感）
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
  ctx.beginPath();
  for (let p = 32; p < 256; p += 32) {
    ctx.moveTo(p + 1.5, 0);
    ctx.lineTo(p + 1.5, 256);
    ctx.moveTo(0, p + 1.5);
    ctx.lineTo(256, p + 1.5);
  }
  ctx.stroke();

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * 单 Pass 军工战术蒙皮着色器（半球天空光 + 主日光漫反射 + 哑光金属高光 + 逆光冷冽菲涅尔边缘高光 + 指数大气雾）
 */
export function createMilitaryAirframeMaterial(
  panelTex: CanvasTexture | null,
  sunDir: Vector3,
  fogColor: Color,
  fogDensity: number
): ShaderMaterial {
  return new ShaderMaterial({
    uniforms: {
      uMap: { value: panelTex },
      uHasMap: { value: panelTex ? 1.0 : 0.0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uSkyColor: { value: new Color(0x88bce8) },
      uGroundBounce: { value: new Color(0x4b534d) },
      uFogColor: { value: fogColor.clone() },
      uFogDensity: { value: fogDensity }
    },
    vertexShader: `
      attribute vec4 aColorMetal;
      varying vec3 vNormalWorld;
      varying vec3 vWorldPos;
      varying float vViewDist;
      varying vec2 vUv;
      varying vec4 vColorMetal;
      void main() {
        vUv = uv;
        vColorMetal = aColorMetal;
        vec4 localPos = vec4(position, 1.0);
        vec3 localNorm = normal;
        #ifdef USE_INSTANCING
          localPos = instanceMatrix * localPos;
          localNorm = mat3(instanceMatrix) * localNorm;
        #endif
        vNormalWorld = normalize(mat3(modelMatrix) * localNorm);
        vec4 worldPos = modelMatrix * localPos;
        vWorldPos = worldPos.xyz;
        vec4 mvPos = viewMatrix * worldPos;
        vViewDist = length(mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform float uHasMap;
      uniform vec3 uSunDir;
      uniform vec3 uSkyColor;
      uniform vec3 uGroundBounce;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      varying vec3 vNormalWorld;
      varying vec3 vWorldPos;
      varying float vViewDist;
      varying vec2 vUv;
      varying vec4 vColorMetal;
      void main() {
        vec3 N = normalize(vNormalWorld);
        vec3 L = normalize(uSunDir);
        vec3 viewDirW = normalize(cameraPosition - vWorldPos);

        vec3 baseCol = vColorMetal.rgb;
        float metal = vColorMetal.a;
        if (uHasMap > 0.5) {
          vec3 texCol = texture2D(uMap, vUv).rgb;
          baseCol *= mix(vec3(1.0), texCol * 1.12, 0.72);
        }

        // 半球环境光 + 主日光（军工高对比明暗交界）
        float hemiMix = N.y * 0.5 + 0.5;
        vec3 ambient = mix(uGroundBounce, uSkyColor, hemiMix) * (0.58 - metal * 0.12);
        float ndl = max(dot(N, L), 0.0);
        float wrap = max(dot(N, L) * 0.5 + 0.5, 0.0);
        vec3 diffuse = vec3(1.06, 1.0, 0.91) * (ndl * 0.92 + wrap * wrap * 0.12);

        // Blinn-Phong 哑光金属高光（乘法链替代 pow，零昂贵 transcendental ALU）
        vec3 H = normalize(L + viewDirW);
        float ndh = max(dot(N, H), 0.0);
        float h2 = ndh * ndh;
        float h4 = h2 * h2;
        float h16 = h4 * h4 * h4 * h4;
        float h64 = h16 * h16 * h16 * h16;
        float spec = mix(h16 * 0.24, h64 * 0.85, metal);

        // 逆光/掠射冷冽菲涅尔边缘高光（摆脱塑料积木感的关键一笔）
        float ndv = max(dot(N, viewDirW), 0.0);
        float invNdv = 1.0 - ndv;
        float fresnel = invNdv * invNdv * invNdv;
        vec3 rimCol = mix(uSkyColor, vec3(0.96, 0.98, 1.0), 0.52);
        vec3 rim = rimCol * fresnel * mix(0.28, 0.62, metal) * (0.45 + 0.55 * hemiMix);

        vec3 col = baseCol * (ambient + diffuse) + vec3(1.0, 0.97, 0.92) * spec + rim;

        // 与场景一致的快速大气透视雾
        float fd = uFogDensity * vViewDist;
        float fogFactor = 1.0 - 1.0 / (1.0 + fd * (1.0 + 0.5 * fd));
        col = mix(col, uFogColor, clamp(fogFactor, 0.0, 1.0));

        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 镀膜座舱盖单 Pass 菲涅尔光学着色器（F-16 暖金镀膜 / HARV & Su-35 冷蓝军工防雷达镀膜）
 */
function createCanopyShaderMaterial(kind: AirframeKind, sunDir: Vector3): ShaderMaterial {
  const isGold = kind === 'f16';
  return new ShaderMaterial({
    transparent: true,
    depthWrite: true,
    uniforms: {
      uSunDir: { value: sunDir.clone().normalize() },
      uTint: { value: new Color(isGold ? 0x765c22 : 0x183146) },
      uReflect: { value: new Color(isGold ? 0xffe08c : 0xa4e0ff) }
    },
    vertexShader: `
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uTint;
      uniform vec3 uReflect;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vec3 N = normalize(vNormalW);
        vec3 L = normalize(uSunDir);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float ndv = max(dot(N, V), 0.0);
        float f1 = 1.0 - ndv;
        float fresnel = f1 * f1;
        vec3 H = normalize(L + V);
        float ndh = max(dot(N, H), 0.0);
        float h4 = ndh * ndh * ndh * ndh;
        float h16 = h4 * h4 * h4 * h4;
        float spec = h16 * h16 * h16 * h16 * 1.4;
        float skyBand = smoothstep(-0.1, 0.7, reflect(-V, N).y);
        vec3 env = mix(uTint * 0.75, uReflect * 0.96, skyBand);
        vec3 col = mix(uTint, env, 0.42 + 0.54 * fresnel) + vec3(1.0, 0.97, 0.88) * spec;
        float alpha = clamp(0.74 + 0.22 * fresnel + spec * 0.25, 0.0, 0.96);
        gl_FragColor = vec4(col, alpha);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 单 Draw Call 程序化体积加力尾焰 ShaderMaterial：
 * 替代旧版 5 个叠加圆锥 Mesh，在片元中动态合成：
 * - 视角菲涅尔柔和体积边界（无硬几何边）
 * - 随油门与时间高速脉动的蓝白马赫钻石激波菱形（Shock Diamonds）
 * - 军推琥珀橙 / 满加力冰蓝炽白物理色温无缝切换
 */
export function createAfterburnerPlumeMaterial(): {
  material: ShaderMaterial;
  uniforms: AfterburnerPlumeUniforms;
} {
  const uniforms: AfterburnerPlumeUniforms = {
    uTime: { value: 0 },
    uIntensity: { value: 0 },
    uAfterburner: { value: 0 }
  };

  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
    uniforms,
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalV;
      varying vec3 vViewDirV;
      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormalV = normalize(normalMatrix * normal);
        vViewDirV = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uIntensity;
      uniform float uAfterburner;
      varying vec2 vUv;
      varying vec3 vNormalV;
      varying vec3 vViewDirV;

      void main() {
        // vUv.y: 0.0 在喷口根部 -> 1.0 在尾焰末端
        float axial = clamp(vUv.y, 0.0, 1.0);
        float edge = abs(dot(normalize(vNormalV), normalize(vViewDirV)));
        // 兼容正后方追尾与侧方轨道视角，保证低掠射角依然饱满通透
        float softEdge = smoothstep(0.03, 0.48, edge);

        // 沿轴向衰减与喷口根部炽热过渡
        float rootFade = smoothstep(0.0, 0.04, axial);
        float invAx = 1.0 - axial;
        float tailFade = mix(invAx * invAx, invAx * sqrt(max(invAx, 0.0)), uAfterburner);

        // 紊流高频闪动（零纹理采样，纯三角波合成）
        float turb = 0.90 + 0.10 * sin(axial * 30.0 - uTime * 46.0 + sin(vUv.x * 18.84));

        // 程序化马赫钻石激波核（4~5 节随加力显影的炽白菱形驻波）
        float wave = max(0.0, cos((axial * 28.0) - uTime * 9.0));
        float w2 = wave * wave;
        float machDiamond = w2 * w2 * smoothstep(0.02, 0.10, axial) * invAx;
        float nozzleHot = invAx * invAx * invAx * invAx;
        float coreBeam = (0.35 + 0.65 * softEdge) * invAx;

        // 军推色温（暖琥珀橙） vs 满加力色温（冰蓝电离外焰 + 炽白马赫钻石核）
        vec3 milOuter = vec3(1.0, 0.46, 0.12);
        vec3 milCore = vec3(1.0, 0.88, 0.62);
        vec3 abOuter = vec3(0.32, 0.68, 1.0);
        vec3 abWarmTip = vec3(1.0, 0.66, 0.28);
        vec3 abDiamond = vec3(0.98, 0.99, 1.0);

        vec3 outerCol = mix(milOuter, mix(abOuter, abWarmTip, smoothstep(0.40, 0.94, axial)), uAfterburner);
        vec3 innerCol = mix(milCore, abDiamond, uAfterburner);

        vec3 col = outerCol * (0.45 + 0.85 * softEdge)
                 + innerCol * (coreBeam * (0.55 + 0.65 * uAfterburner) + nozzleHot * 0.85)
                 + abDiamond * machDiamond * uAfterburner * 1.55;

        float alpha = clamp(
          (0.38 + 0.55 * softEdge + coreBeam * 0.35 + machDiamond * uAfterburner * 0.65)
          * rootFade * tailFade * turb * uIntensity,
          0.0,
          1.0
        );
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(col * alpha, alpha);
      }
    `
  });

  return { material, uniforms };
}

/**
 * 构建座舱视角极简低遮挡风挡框架 + 眩光罩 + HUD 玻璃组合器框（仅座舱视角可见，1 DC）
 */
function createCockpitFrameMesh(scale: number): Mesh {
  const parts: StaticGeoPart[] = [];
  const frameCol = 0x161c24;
  const hudGlassFrame = 0x263442;

  // 1. 仪表台顶部防眩光罩（位于视野最下方，绝不遮挡 HUD 中央区）
  parts.push({
    geometry: new BoxGeometry(1.15 * scale, 0.14 * scale, 0.65 * scale),
    matrix: makeTransform(0, 0.62 * scale, -3.28 * scale, 0.12, 0, 0),
    color: frameCol,
    metalness: 0.1
  });

  // 2. HUD 衍射玻璃组合器两侧立柱（精准框于俯仰梯外沿，极细无遮挡）
  for (const side of [-1, 1]) {
    parts.push({
      geometry: new BoxGeometry(0.014 * scale, 0.36 * scale, 0.022 * scale),
      matrix: makeTransform(side * 0.34 * scale, 0.94 * scale, -3.22 * scale, -0.26, 0, side * 0.05),
      color: hudGlassFrame,
      metalness: 0.45
    });
  }
  // HUD 顶框细横梁
  parts.push({
    geometry: new BoxGeometry(0.68 * scale, 0.012 * scale, 0.02 * scale),
    matrix: makeTransform(0, 1.12 * scale, -3.17 * scale),
    color: hudGlassFrame,
    metalness: 0.45
  });

  // 3. 左右风挡斜侧柱（落于视野最外侧边缘，增强速度与滚转空间参考，绝不遮挡刻度尺）
  for (const side of [-1, 1]) {
    parts.push({
      geometry: new BoxGeometry(0.028 * scale, 0.72 * scale, 0.036 * scale),
      matrix: makeTransform(side * 0.58 * scale, 1.04 * scale, -3.02 * scale, -0.42, 0, side * 0.34),
      color: frameCol,
      metalness: 0.2
    });
  }

  const geo = mergeStaticGeometries(parts, true);
  const mat = new MeshBasicMaterial({ color: 0x18202a });
  const mesh = new Mesh(geo, mat);
  mesh.visible = false;
  return mesh;
}

/**
 * 构建三机型彻底合批的 DCS Lite 军工战机模型：
 * - 静态机身（机身/雷达罩/空速管/进气道/边条/主翼/翼尖滑轨/固定垂尾/腹鳍/尾锥/座椅）= 1 Draw Call
 * - 镀膜座舱盖 = 1 Draw Call
 * - 同步全动平尾 = 1 Draw Call
 * - 副翼(2) + 方向舵(1~2) + 矢量喷口(1~2) + 单 DC 程序化体积尾焰(1~2)
 * - 起落架全部合批 = 1 Draw Call（收起时 0 DC）
 */
export function createFighterRig(
  kind: AirframeKind,
  panelTex: CanvasTexture | null,
  sunDir: Vector3,
  fogColor: Color,
  fogDensity: number
): FighterRig {
  const root = new Group();
  const airframeMat = createMilitaryAirframeMaterial(panelTex, sunDir, fogColor, fogDensity);
  const canopyMat = createCanopyShaderMaterial(kind, sunDir);

  // 军工配色方案（低可视战术涂装 vs NASA 高对比科研涂装）
  const baseBody = kind === 'f16' ? 0x7b8996 : kind === 'fa18_harv' ? 0xe4eaf0 : 0x7c93a6;
  const upperCamo = kind === 'f16' ? 0x5c6976 : kind === 'fa18_harv' ? 0x1c4b85 : 0x546c82;
  const radomeCol = kind === 'f16' ? 0x39424b : kind === 'fa18_harv' ? 0x263240 : 0x313c46;
  const accentCol = kind === 'fa18_harv' ? 0xc4372f : kind === 'su35' ? 0x9bb2c4 : 0x4b5865;
  const darkCavity = 0x11151b;
  const titaniumCol = 0x3d4652;
  const controlCol = kind === 'fa18_harv' ? 0xd2dce6 : 0x6c7c8a;

  const scale = kind === 'su35' ? 1.28 : kind === 'fa18_harv' ? 1.1 : 1.0;
  const staticParts: StaticGeoPart[] = [];

  // ==================== 1. 流线多截面放样机身 + 锥形雷达罩 ====================
  if (kind === 'f16') {
    // 尖锐雷达罩段
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -7.9, rx: 0.02, ryTop: 0.02, ryBot: 0.02, yOffset: -0.06, power: 2.0 },
          { z: -6.9, rx: 0.24, ryTop: 0.22, ryBot: 0.2, yOffset: -0.05, power: 2.0 },
          { z: -5.6, rx: 0.48, ryTop: 0.44, ryBot: 0.36, yOffset: -0.02, power: 2.1 },
          { z: -4.45, rx: 0.62, ryTop: 0.56, ryBot: 0.42, yOffset: 0.0, power: 2.2 }
        ],
        14
      ),
      color: radomeCol,
      metalness: 0.12
    });
    // 翼身融合流线主机身
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -4.45, rx: 0.62, ryTop: 0.56, ryBot: 0.42, yOffset: 0.0, power: 2.2 },
          { z: -2.6, rx: 0.86, ryTop: 0.58, ryBot: 0.46, yOffset: 0.02, power: 2.5 },
          { z: -0.6, rx: 1.08, ryTop: 0.64, ryBot: 0.56, yOffset: 0.0, power: 2.6 },
          { z: 1.8, rx: 1.02, ryTop: 0.66, ryBot: 0.54, yOffset: 0.0, power: 2.5 },
          { z: 3.8, rx: 0.82, ryTop: 0.58, ryBot: 0.48, yOffset: -0.02, power: 2.3 },
          { z: 4.95, rx: 0.6, ryTop: 0.55, ryBot: 0.52, yOffset: -0.04, power: 2.0 }
        ],
        16
      ),
      color: baseBody,
      metalness: 0.24
    });
    // 背脊整流罩（顺滑脊梁）
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -1.1, rx: 0.38, ryTop: 0.36, ryBot: 0.08, yOffset: 0.48, power: 2.4 },
          { z: 1.4, rx: 0.34, ryTop: 0.32, ryBot: 0.08, yOffset: 0.48, power: 2.4 },
          { z: 3.9, rx: 0.26, ryTop: 0.28, ryBot: 0.08, yOffset: 0.44, power: 2.3 },
          { z: 4.85, rx: 0.14, ryTop: 0.16, ryBot: 0.06, yOffset: 0.38, power: 2.0 }
        ],
        10
      ),
      color: upperCamo,
      metalness: 0.2
    });
    // 标志性颌下大开口进气道（带真实唇口斜切与黑腔）
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -2.95, rx: 0.56, ryTop: 0.12, ryBot: 0.38, yOffset: -0.44, power: 2.8 },
          { z: -2.2, rx: 0.62, ryTop: 0.18, ryBot: 0.44, yOffset: -0.46, power: 2.8 },
          { z: -0.4, rx: 0.64, ryTop: 0.22, ryBot: 0.42, yOffset: -0.4, power: 2.5 },
          { z: 1.4, rx: 0.52, ryTop: 0.16, ryBot: 0.26, yOffset: -0.32, power: 2.2 }
        ],
        12
      ),
      color: upperCamo,
      metalness: 0.22
    });
    staticParts.push({
      geometry: new BoxGeometry(0.96, 0.36, 0.14),
      matrix: makeTransform(0, -0.58, -2.92, 0.16, 0, 0),
      color: darkCavity,
      metalness: 0.05
    });
    // 机腹标志性双外倾腹鳍（Ventral Fins）
    for (const side of [-1, 1]) {
      staticParts.push({
        geometry: createSweptVerticalFin({
          height: 0.56,
          rootLeadZ: -0.7,
          rootTrailZ: 0.65,
          tipLeadZ: -0.25,
          tipTrailZ: 0.55,
          rootThick: 0.055,
          tipThick: 0.025
        }),
        matrix: makeTransform(side * 0.44, -0.44, 3.65, 0, 0, side * (Math.PI - 0.24)),
        color: upperCamo,
        metalness: 0.22
      });
    }
    // 尾部双侧减速板整流尾撑
    for (const side of [-1, 1]) {
      staticParts.push({
        geometry: new BoxGeometry(0.24, 0.22, 1.25),
        matrix: makeTransform(side * 0.66, -0.02, 4.55),
        color: titaniumCol,
        metalness: 0.55
      });
    }
  } else if (kind === 'fa18_harv') {
    // F/A-18 HARV：修长机头 + 宽大双发扁平机身 + 侧置 D 型进气道 + NASA 蓝红条纹
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -7.7 * scale, rx: 0.02 * scale, ryTop: 0.02 * scale, ryBot: 0.02 * scale, yOffset: -0.05 * scale },
          { z: -6.4 * scale, rx: 0.28 * scale, ryTop: 0.26 * scale, ryBot: 0.22 * scale, yOffset: -0.03 * scale },
          { z: -4.7 * scale, rx: 0.56 * scale, ryTop: 0.5 * scale, ryBot: 0.4 * scale, yOffset: 0 },
        ],
        14
      ),
      color: radomeCol,
      metalness: 0.12
    });
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -4.7 * scale, rx: 0.56 * scale, ryTop: 0.5 * scale, ryBot: 0.4 * scale, yOffset: 0, power: 2.2 },
          { z: -2.4 * scale, rx: 0.85 * scale, ryTop: 0.54 * scale, ryBot: 0.44 * scale, yOffset: 0.02 * scale, power: 2.5 },
          { z: -0.2 * scale, rx: 1.28 * scale, ryTop: 0.58 * scale, ryBot: 0.48 * scale, yOffset: 0, power: 3.0 },
          { z: 2.6 * scale, rx: 1.32 * scale, ryTop: 0.56 * scale, ryBot: 0.46 * scale, yOffset: -0.02 * scale, power: 3.0 },
          { z: 4.95 * scale, rx: 1.18 * scale, ryTop: 0.48 * scale, ryBot: 0.44 * scale, yOffset: -0.04 * scale, power: 2.8 }
        ],
        16
      ),
      color: baseBody,
      metalness: 0.2
    });
    // NASA 标志性海军蓝背脊与红色装饰细条
    staticParts.push({
      geometry: new BoxGeometry(0.68 * scale, 0.24 * scale, 5.4 * scale),
      matrix: makeTransform(0, 0.52 * scale, 1.45 * scale),
      color: upperCamo,
      metalness: 0.22
    });
    for (const side of [-1, 1]) {
      // 机身两侧 D 形进气道 + 黑腔
      staticParts.push({
        geometry: new BoxGeometry(0.54 * scale, 0.52 * scale, 3.6 * scale),
        matrix: makeTransform(side * 0.96 * scale, -0.18 * scale, -0.5 * scale),
        color: baseBody,
        metalness: 0.22
      });
      staticParts.push({
        geometry: new BoxGeometry(0.42 * scale, 0.4 * scale, 0.14 * scale),
        matrix: makeTransform(side * 0.96 * scale, -0.18 * scale, -2.32 * scale),
        color: darkCavity,
        metalness: 0.05
      });
      // NASA 蓝/红机身侧条纹
      staticParts.push({
        geometry: new BoxGeometry(0.06 * scale, 0.14 * scale, 5.2 * scale),
        matrix: makeTransform(side * 1.26 * scale, 0.08 * scale, 1.2 * scale),
        color: upperCamo,
        metalness: 0.18
      });
      staticParts.push({
        geometry: new BoxGeometry(0.06 * scale, 0.06 * scale, 4.8 * scale),
        matrix: makeTransform(side * 1.27 * scale, -0.02 * scale, 1.1 * scale),
        color: accentCol,
        metalness: 0.15
      });
    }
  } else {
    // Su-35S Flanker-E：标志性微下垂修长鹅颈机头 + 扁平中央升力体 + 宽距双发短舱 + 尾锥 Stinger
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -8.3 * scale, rx: 0.02 * scale, ryTop: 0.02 * scale, ryBot: 0.02 * scale, yOffset: -0.24 * scale },
          { z: -6.8 * scale, rx: 0.3 * scale, ryTop: 0.28 * scale, ryBot: 0.24 * scale, yOffset: -0.14 * scale },
          { z: -5.1 * scale, rx: 0.56 * scale, ryTop: 0.52 * scale, ryBot: 0.42 * scale, yOffset: -0.02 * scale }
        ],
        14
      ),
      color: radomeCol,
      metalness: 0.14
    });
    // 中央扁平升力体机身
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: -5.1 * scale, rx: 0.56 * scale, ryTop: 0.52 * scale, ryBot: 0.42 * scale, yOffset: -0.02 * scale, power: 2.2 },
          { z: -2.6 * scale, rx: 1.05 * scale, ryTop: 0.56 * scale, ryBot: 0.36 * scale, yOffset: 0.04 * scale, power: 2.8 },
          { z: 0.2 * scale, rx: 1.62 * scale, ryTop: 0.48 * scale, ryBot: 0.26 * scale, yOffset: 0.08 * scale, power: 3.2 },
          { z: 3.4 * scale, rx: 1.56 * scale, ryTop: 0.42 * scale, ryBot: 0.22 * scale, yOffset: 0.06 * scale, power: 3.2 },
          { z: 5.2 * scale, rx: 0.92 * scale, ryTop: 0.3 * scale, ryBot: 0.18 * scale, yOffset: 0.04 * scale, power: 2.6 }
        ],
        16
      ),
      color: baseBody,
      metalness: 0.26
    });
    // Su-35 标志性修长中央尾锥 Stinger
    staticParts.push({
      geometry: createLoftedFuselage(
        [
          { z: 4.5 * scale, rx: 0.32 * scale, ryTop: 0.26 * scale, ryBot: 0.18 * scale, yOffset: 0.06 * scale },
          { z: 6.2 * scale, rx: 0.22 * scale, ryTop: 0.18 * scale, ryBot: 0.14 * scale, yOffset: 0.04 * scale },
          { z: 7.45 * scale, rx: 0.05 * scale, ryTop: 0.05 * scale, ryBot: 0.04 * scale, yOffset: 0.02 * scale }
        ],
        10
      ),
      color: upperCamo,
      metalness: 0.24
    });
    // 宽间距双发发动机短舱（尾部钛合金烧蚀段）+ 机腹双矩形斜切进气道
    for (const side of [-1, 1]) {
      const nx = side * 0.92 * scale;
      staticParts.push({
        geometry: createLoftedFuselage(
          [
            { z: -1.6 * scale, rx: 0.48 * scale, ryTop: 0.34 * scale, ryBot: 0.38 * scale, yOffset: -0.34 * scale, power: 2.8 },
            { z: 1.4 * scale, rx: 0.56 * scale, ryTop: 0.46 * scale, ryBot: 0.46 * scale, yOffset: -0.14 * scale, power: 2.4 },
            { z: 4.2 * scale, rx: 0.54 * scale, ryTop: 0.48 * scale, ryBot: 0.46 * scale, yOffset: -0.08 * scale, power: 2.1 }
          ],
          12
        ),
        matrix: makeTransform(nx, 0, 0),
        color: upperCamo,
        metalness: 0.26
      });
      // 烧蚀钛合金后短舱段
      staticParts.push({
        geometry: createLoftedFuselage(
          [
            { z: 4.2 * scale, rx: 0.54 * scale, ryTop: 0.48 * scale, ryBot: 0.46 * scale, yOffset: -0.08 * scale },
            { z: 5.45 * scale, rx: 0.46 * scale, ryTop: 0.45 * scale, ryBot: 0.44 * scale, yOffset: -0.08 * scale }
          ],
          12
        ),
        matrix: makeTransform(nx, 0, 0),
        color: titaniumCol,
        metalness: 0.68
      });
      // 进气口黑腔
      staticParts.push({
        geometry: new BoxGeometry(0.76 * scale, 0.54 * scale, 0.14 * scale),
        matrix: makeTransform(nx, -0.38 * scale, -1.62 * scale, 0.22, 0, 0),
        color: darkCavity,
        metalness: 0.05
      });
    }
  }

  // 空速管（机头尖端）
  const noseTipZ = kind === 'su35' ? -8.75 * scale : kind === 'fa18_harv' ? -8.12 * scale : -8.35;
  const noseTipY = kind === 'su35' ? -0.25 * scale : -0.05 * scale;
  staticParts.push({
    geometry: new CylinderGeometry(0.016 * scale, 0.032 * scale, 0.9 * scale, 6),
    matrix: makeTransform(0, noseTipY, noseTipZ, Math.PI / 2, 0, 0),
    color: titaniumCol,
    metalness: 0.72
  });

  // 座舱底座边框 + 极简弹射座椅头枕（透过镀膜座舱盖隐约可见，大幅提升军工细节感）
  const canopyZ = kind === 'su35' ? -3.15 * scale : -2.55 * scale;
  const canopyY = kind === 'su35' ? 0.58 * scale : 0.52 * scale;
  staticParts.push({
    geometry: new BoxGeometry(0.76 * scale, 0.14 * scale, 2.5 * scale),
    matrix: makeTransform(0, canopyY - 0.16 * scale, canopyZ),
    color: radomeCol,
    metalness: 0.2
  });
  staticParts.push({
    geometry: new BoxGeometry(0.26 * scale, 0.36 * scale, 0.28 * scale),
    matrix: makeTransform(0, canopyY + 0.08 * scale, canopyZ + 0.32 * scale, -0.22, 0, 0),
    color: 0x20262e,
    metalness: 0.15
  });

  // ==================== 2. 真实翼型后掠主翼 + LERX 边条 + 翼尖挂架 ====================
  const wingSpan = kind === 'su35' ? 14.8 : kind === 'fa18_harv' ? 11.4 : 9.4;
  const halfSpan = wingSpan * 0.5;
  const rootX = kind === 'su35' ? 1.38 * scale : kind === 'fa18_harv' ? 1.12 * scale : 0.88;
  const wingRootLead = kind === 'su35' ? -1.4 * scale : kind === 'fa18_harv' ? -1.3 * scale : -1.55;
  const wingRootTrail = kind === 'su35' ? 2.55 * scale : kind === 'fa18_harv' ? 2.35 * scale : 2.3;
  const wingTipLead = kind === 'su35' ? 1.45 * scale : kind === 'fa18_harv' ? 0.65 * scale : 1.05;
  const wingTipTrail = kind === 'su35' ? 2.65 * scale : kind === 'fa18_harv' ? 1.95 * scale : 2.15;

  for (const side of [-1, 1] as const) {
    staticParts.push({
      geometry: createTaperedSweptWing({
        rootX,
        tipX: halfSpan,
        rootLeadZ: wingRootLead,
        rootTrailZ: wingRootTrail,
        tipLeadZ: wingTipLead,
        tipTrailZ: wingTipTrail,
        rootY: 0.04 * scale,
        tipY: (kind === 'fa18_harv' ? -0.08 : 0.0) * scale,
        rootThick: 0.24 * scale,
        tipThick: 0.075 * scale,
        side
      }),
      color: baseBody,
      metalness: 0.24
    });

    // 平滑大边条 LERX（融合机头与主翼前缘）
    const lerxTipX = kind === 'fa18_harv' ? rootX * 1.45 : rootX * 1.32;
    const lerxFrontZ = kind === 'fa18_harv' ? -4.1 * scale : -3.45 * scale;
    staticParts.push({
      geometry: createTaperedSweptWing({
        rootX: 0.46 * scale,
        tipX: lerxTipX,
        rootLeadZ: lerxFrontZ,
        rootTrailZ: wingRootLead + 0.55 * scale,
        tipLeadZ: wingRootLead - 0.55 * scale,
        tipTrailZ: wingRootLead + 0.5 * scale,
        rootY: 0.08 * scale,
        tipY: 0.05 * scale,
        rootThick: 0.13 * scale,
        tipThick: 0.06 * scale,
        side
      }),
      color: kind === 'fa18_harv' ? accentCol : upperCamo,
      metalness: 0.22
    });

    // 翼尖滑轨（AIM-9 / 验证弹发射导轨）
    staticParts.push({
      geometry: new BoxGeometry(0.11 * scale, 0.08 * scale, 1.95 * scale),
      matrix: makeTransform(side * (halfSpan + 0.05 * scale), 0.0, (wingTipLead + wingTipTrail) * 0.5),
      color: radomeCol,
      metalness: 0.32
    });

    // 翼下战术挂架（Su-35 / F-16）
    if (kind !== 'fa18_harv') {
      const pylonX = side * halfSpan * 0.52;
      staticParts.push({
        geometry: new BoxGeometry(0.11 * scale, 0.32 * scale, 1.45 * scale),
        matrix: makeTransform(pylonX, -0.18 * scale, 0.75 * scale),
        color: upperCamo,
        metalness: 0.24
      });
    }
  }

  // ==================== 3. 后掠垂直尾翼固定段（彻底告别方盒） ====================
  const finPositions =
    kind === 'f16'
      ? [{ x: 0, tiltZ: 0, z: 3.55, h: 2.55 }]
      : kind === 'fa18_harv'
        ? [
            { x: -1.12 * scale, tiltZ: 0.34, z: 3.45 * scale, h: 2.25 * scale },
            { x: 1.12 * scale, tiltZ: -0.34, z: 3.45 * scale, h: 2.25 * scale }
          ]
        : [
            { x: -1.42 * scale, tiltZ: 0.07, z: 3.95 * scale, h: 2.55 * scale },
            { x: 1.42 * scale, tiltZ: -0.07, z: 3.95 * scale, h: 2.55 * scale }
          ];

  for (const fp of finPositions) {
    staticParts.push({
      geometry: createSweptVerticalFin({
        height: fp.h,
        rootLeadZ: -1.25 * scale,
        rootTrailZ: 0.55 * scale,
        tipLeadZ: 0.05 * scale,
        tipTrailZ: 0.85 * scale,
        rootThick: 0.16 * scale,
        tipThick: 0.055 * scale
      }),
      matrix: makeTransform(fp.x, 0.36 * scale, fp.z, 0, 0, fp.tiltZ),
      color: upperCamo,
      metalness: 0.24
    });
    // 垂尾顶部涂装色带 / 电子战天线整流帽
    staticParts.push({
      geometry: new BoxGeometry(0.08 * scale, 0.18 * scale, 0.82 * scale),
      matrix: makeTransform(
        fp.x - Math.sin(fp.tiltZ) * fp.h,
        0.36 * scale + Math.cos(fp.tiltZ) * fp.h,
        fp.z + 0.45 * scale,
        0,
        0,
        fp.tiltZ
      ),
      color: accentCol,
      metalness: 0.2
    });
  }

  // 合批所有静态机身部件为单个 Mesh（1 Draw Call！）
  const staticAirframeGeo = mergeStaticGeometries(staticParts, true);
  const staticAirframeMesh = new Mesh(staticAirframeGeo, airframeMat);
  root.add(staticAirframeMesh);

  // ==================== 4. 气泡镀膜座舱盖（1 Draw Call） ====================
  const canopyGeo = createBubbleCanopyGeo(
    0.42 * scale,
    0.46 * scale,
    (kind === 'su35' ? 3.1 : 2.75) * scale
  );
  const canopyMesh = new Mesh(canopyGeo, canopyMat);
  canopyMesh.position.set(0, canopyY + 0.04 * scale, canopyZ);
  root.add(canopyMesh);

  // ==================== 5. 极简座舱风挡框（仅 cockpit 视角可见，外部 0 DC） ====================
  const cockpitFrame = createCockpitFrameMesh(scale);
  root.add(cockpitFrame);

  // ==================== 6. 可动操纵面：同步后掠全动平尾（合并 1 DC）+ 副翼（2 DC）+ 方向舵 ====================
  const tailRootX = kind === 'su35' ? 1.48 * scale : kind === 'fa18_harv' ? 1.15 * scale : 0.72;
  const tailTipX = tailRootX + 2.35 * scale;
  const elevParts: StaticGeoPart[] = [
    {
      geometry: createTaperedSweptWing({
        rootX: tailRootX,
        tipX: tailTipX,
        rootLeadZ: -0.65 * scale,
        rootTrailZ: 0.82 * scale,
        tipLeadZ: 0.28 * scale,
        tipTrailZ: 0.96 * scale,
        rootY: 0,
        tipY: -0.08 * scale,
        rootThick: 0.11 * scale,
        tipThick: 0.045 * scale,
        side: 1
      }),
      color: controlCol,
      metalness: 0.24
    },
    {
      geometry: createTaperedSweptWing({
        rootX: tailRootX,
        tipX: tailTipX,
        rootLeadZ: -0.65 * scale,
        rootTrailZ: 0.82 * scale,
        tipLeadZ: 0.28 * scale,
        tipTrailZ: 0.96 * scale,
        rootY: 0,
        tipY: -0.08 * scale,
        rootThick: 0.11 * scale,
        tipThick: 0.045 * scale,
        side: -1
      }),
      color: controlCol,
      metalness: 0.24
    }
  ];
  const elevators = new Group();
  elevators.position.set(0, -0.05 * scale, (kind === 'su35' ? 4.85 : 4.25) * scale);
  elevators.add(new Mesh(mergeStaticGeometries(elevParts, true), airframeMat));
  root.add(elevators);

  // 左右差动副翼
  const ailWidth = (halfSpan - rootX) * 0.44;
  const buildAileronGeo = () => {
    const g = new BoxGeometry(ailWidth, 0.075 * scale, 0.46 * scale);
    g.translate(0, 0, 0.23 * scale);
    return mergeStaticGeometries([{ geometry: g, color: controlCol, metalness: 0.22 }], true);
  };
  const sharedAilGeo = buildAileronGeo();

  const rightAileron = new Group();
  rightAileron.position.set(rootX + (halfSpan - rootX) * 0.56, 0.0, (wingRootTrail + wingTipTrail) * 0.5 - 0.15 * scale);
  rightAileron.add(new Mesh(sharedAilGeo, airframeMat));
  root.add(rightAileron);

  const leftAileron = new Group();
  leftAileron.position.set(-(rootX + (halfSpan - rootX) * 0.56), 0.0, (wingRootTrail + wingTipTrail) * 0.5 - 0.15 * scale);
  leftAileron.add(new Mesh(sharedAilGeo, airframeMat));
  root.add(leftAileron);

  // 方向舵（带后掠轮廓）
  const rudders: Group[] = [];
  const rudderGeo = mergeStaticGeometries(
    [
      {
        geometry: createSweptVerticalFin({
          height: 1.85 * scale,
          rootLeadZ: 0,
          rootTrailZ: 0.48 * scale,
          tipLeadZ: 0.28 * scale,
          tipTrailZ: 0.62 * scale,
          rootThick: 0.08 * scale,
          tipThick: 0.035 * scale
        }),
        color: controlCol,
        metalness: 0.22
      }
    ],
    true
  );
  for (const fp of finPositions) {
    const finAnchor = new Group();
    finAnchor.position.set(fp.x, 0.42 * scale, fp.z + 0.52 * scale);
    finAnchor.rotation.z = fp.tiltZ;
    const rudderPivot = new Group();
    rudderPivot.add(new Mesh(rudderGeo, airframeMat));
    finAnchor.add(rudderPivot);
    root.add(finAnchor);
    rudders.push(rudderPivot);
  }

  // ==================== 7. 矢量喷口（含 HARV 偏流片合并 1 DC/发）+ 单 DC 体积马赫尾焰 ====================
  const nozzles: NozzleRig[] = [];
  const nozzleDefs =
    kind === 'f16'
      ? [{ x: 0, y: -0.04, z: 4.92, cantRoll: 0 }]
      : kind === 'fa18_harv'
        ? [
            { x: -0.66 * scale, y: -0.05 * scale, z: 4.95 * scale, cantRoll: 0 },
            { x: 0.66 * scale, y: -0.05 * scale, z: 4.95 * scale, cantRoll: 0 }
          ]
        : [
            { x: -0.92 * scale, y: -0.08 * scale, z: 5.45 * scale, cantRoll: (32 * Math.PI) / 180 },
            { x: 0.92 * scale, y: -0.08 * scale, z: 5.45 * scale, cantRoll: (-32 * Math.PI) / 180 }
          ];

  // 单喷口合并几何（外收敛金属鱼鳞片 + 内腔热暗环 + HARV 3 偏流片 -> 仅 1 DC！）
  const nozzleParts: StaticGeoPart[] = [
    {
      geometry: new CylinderGeometry(0.41 * scale, 0.54 * scale, 1.12 * scale, 14, 1, false),
      matrix: makeTransform(0, 0, 0.5 * scale, Math.PI / 2, 0, 0),
      color: titaniumCol,
      metalness: 0.78
    },
    {
      geometry: new CylinderGeometry(0.35 * scale, 0.37 * scale, 0.24 * scale, 12, 1, true),
      matrix: makeTransform(0, 0, 0.96 * scale, Math.PI / 2, 0, 0),
      color: 0x4a2414,
      metalness: 0.15
    }
  ];
  if (kind === 'fa18_harv') {
    for (let p = 0; p < 3; p++) {
      const ang = (p * 2 * Math.PI) / 3;
      nozzleParts.push({
        geometry: new BoxGeometry(0.3 * scale, 0.075 * scale, 0.56 * scale),
        matrix: makeTransform(
          Math.sin(ang) * 0.52 * scale,
          Math.cos(ang) * 0.52 * scale,
          1.02 * scale,
          0,
          0,
          -ang
        ),
        color: accentCol,
        metalness: 0.42
      });
    }
  }
  const sharedNozzleGeo = mergeStaticGeometries(nozzleParts, true);

  // 单 Draw Call 双层体积尾焰合批几何（外层电离焰体 + 内层核心锥合并为 1 个 BufferGeometry = 1 DC！）
  const plumeLen = 5.6 * scale;
  const buildPlumeShell = (rTop: number, rBot: number, len: number, radialSegs: number, heightSegs: number) => {
    const g = new CylinderGeometry(rTop, rBot, len, radialSegs, heightSegs, true);
    const uvAttr = g.getAttribute('uv');
    for (let i = 0; i < uvAttr.count; i++) {
      uvAttr.setY(i, 1.0 - uvAttr.getY(i));
    }
    g.rotateX(-Math.PI / 2);
    g.translate(0, 0, 0.96 * scale + len * 0.5);
    return g;
  };
  const sharedPlumeGeo = mergeStaticGeometries(
    [
      { geometry: buildPlumeShell(0.4 * scale, 0.06 * scale, plumeLen, 12, 6), color: 0xffffff },
      { geometry: buildPlumeShell(0.23 * scale, 0.02 * scale, plumeLen * 0.78, 10, 4), color: 0xffffff }
    ],
    true
  );

  for (const nd of nozzleDefs) {
    const mount = new Group();
    mount.position.set(nd.x, nd.y, nd.z);
    mount.rotation.z = nd.cantRoll;
    root.add(mount);

    const pivot = new Group();
    mount.add(pivot);
    pivot.add(new Mesh(sharedNozzleGeo, airframeMat));

    const { material: plumeMat, uniforms: plumeUniforms } = createAfterburnerPlumeMaterial();
    const plumeMesh = new Mesh(sharedPlumeGeo, plumeMat);
    plumeMesh.visible = false;
    plumeMesh.renderOrder = 20;
    pivot.add(plumeMesh);

    nozzles.push({ pivot, plumeMesh, plumeUniforms, cantRollRad: nd.cantRoll });
  }

  // ==================== 8. 起落架合批（3 组支柱 + 机轮 + 舱门 = 1 Draw Call！） ====================
  const gearGroup = new Group();
  const gearParts: StaticGeoPart[] = [];
  const legLen = 1.52 * scale;
  const strutDefs = [
    { x: 0, z: -3.55 * scale },
    { x: -1.25 * scale, z: 0.65 * scale },
    { x: 1.25 * scale, z: 0.65 * scale }
  ];
  for (const s of strutDefs) {
    gearParts.push({
      geometry: new CylinderGeometry(0.075 * scale, 0.065 * scale, legLen, 8),
      matrix: makeTransform(s.x, -0.42 * scale - legLen * 0.5, s.z),
      color: 0xc2ccd6,
      metalness: 0.55
    });
    gearParts.push({
      geometry: new CylinderGeometry(0.28 * scale, 0.28 * scale, 0.2 * scale, 10),
      matrix: makeTransform(s.x, -0.42 * scale - legLen, s.z, 0, 0, Math.PI / 2),
      color: 0x181c22,
      metalness: 0.05
    });
    // 起落架舱门
    gearParts.push({
      geometry: new BoxGeometry(0.05 * scale, 0.42 * scale, 0.68 * scale),
      matrix: makeTransform(s.x + (s.x >= 0 ? 0.22 : -0.22) * scale, -0.58 * scale, s.z),
      color: baseBody,
      metalness: 0.2
    });
  }
  gearGroup.add(new Mesh(mergeStaticGeometries(gearParts, true), airframeMat));
  root.add(gearGroup);

  const hardpointAnchors =
    kind === 'f16'
      ? [new Vector3(-(halfSpan + 0.05), -0.04, 1.55), new Vector3(halfSpan + 0.05, -0.04, 1.55)]
      : kind === 'su35'
        ? [new Vector3(-halfSpan * 0.52, -0.44 * scale, 0.8 * scale), new Vector3(halfSpan * 0.52, -0.44 * scale, 0.8 * scale)]
        : [];

  const wingtipAnchors: readonly [Vector3, Vector3] = [
    new Vector3(-halfSpan, 0.02 * scale, wingTipTrail),
    new Vector3(halfSpan, 0.02 * scale, wingTipTrail)
  ];

  const staticMeshCount = 1; // 静态合批机身

  return {
    root,
    kind,
    airframeMat,
    canopyMat,
    canopyMesh,
    cockpitFrame,
    elevators,
    leftAileron,
    rightAileron,
    rudders,
    nozzles,
    gearGroup,
    hardpointAnchors,
    wingtipAnchors,
    staticMeshCount
  };
}

/**
 * 构建验证弹共享合批几何（单枚弹体 + 锥头 + 4 片尾翼合批为 1 个 BufferGeometry，配合 InstancedMesh 让多枚导弹共占 1 DC！）
 */
export function createMergedMissileGeometry(isMrGlide: boolean): BufferGeometry {
  const len = isMrGlide ? 3.5 : 2.85;
  const rad = isMrGlide ? 0.11 : 0.088;
  const parts: StaticGeoPart[] = [
    {
      geometry: new CylinderGeometry(rad, rad, len, 10),
      matrix: makeTransform(0, 0, 0, Math.PI / 2, 0, 0),
      color: 0xdce4ec,
      metalness: 0.25
    },
    {
      geometry: new CylinderGeometry(0.015, rad, 0.55, 10),
      matrix: makeTransform(0, 0, -len * 0.5 - 0.27, -Math.PI / 2, 0, 0),
      color: isMrGlide ? 0x2c3844 : 0xd07d1c,
      metalness: 0.2
    }
  ];
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const finShape = new Shape();
    finShape.moveTo(0, 0);
    finShape.lineTo(0.34, 0.12);
    finShape.lineTo(0.34, 0.36);
    finShape.lineTo(0, 0.36);
    finShape.closePath();
    const extOpts: ExtrudeGeometryOptions = { depth: 0.024, bevelEnabled: false };
    const finGeo = new ExtrudeGeometry(finShape, extOpts);
    finGeo.translate(0, -0.18, -0.012);
    finGeo.rotateY(Math.PI / 2);
    parts.push({
      geometry: finGeo,
      matrix: makeTransform(
        Math.cos(ang) * rad * 0.7,
        Math.sin(ang) * rad * 0.7,
        len * 0.4,
        0,
        0,
        ang
      ),
      color: 0x323b45,
      metalness: 0.35
    });
  }
  return mergeStaticGeometries(parts, true);
}
