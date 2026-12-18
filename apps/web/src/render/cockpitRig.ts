import {
  BoxGeometry,
  CanvasTexture,
  ClampToEdgeWrapping,
  Color,
  CylinderGeometry,
  DoubleSide,
  Group,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  PlaneGeometry,
  Quaternion,
  SRGBColorSpace,
  ShaderMaterial,
  SphereGeometry,
  Vector3
} from 'three';
import type { AirframeKind } from '../scenarios/scenarioCatalog.js';
import { ACES_TONEMAP_GLSL, mergeStaticGeometries, type StaticGeoPart } from './airframeBuilder.js';

export interface CockpitRig {
  readonly group: Group;
  readonly frameMesh: Mesh;
  readonly panelMesh: Mesh;
  readonly hudGlassMesh: Mesh;
  readonly structureMat: ShaderMaterial;
  readonly panelMat: ShaderMaterial;
  readonly hudGlassMat: ShaderMaterial;
  readonly kind: AirframeKind;
  readonly hasIrstBall: boolean;
}

const _pos = new Vector3();
const _quat = new Quaternion();
const _scl = new Vector3(1, 1, 1);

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

/**
 * 预烘焙 512x512 高清军工三联发光 MFD 仪表面板贴图（全幅面高密度排布，专为屏幕底沿 21%~24% 宽幅视角优化）：
 * - 左侧 MFD：战术相控阵雷达（IRBIS-E / FCR RWS 扫描扇形、距离弧、敌机回波与锁定矢量）
 * - 中央仪表区：顶排发光告警灯阵 + UFC/ICP 数字窗 + 备用姿态地平仪 ADI + 导航 HSD
 * - 右侧 MFD：发动机/矢量推力发光柱状图（RPM/EGT/FUE/NOZ）与 RWR 威胁告警圆
 * - 机型差异化：Su-35 俄系经典蓝灰内饰面板；F-16/F/A-18 美系炭黑军工面板。
 */
export function createCockpitPanelTexture(
  kind: AirframeKind,
  maxAnisotropy = 4
): CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const baseBg = kind === 'su35' ? '#365266' : kind === 'fa18_harv' ? '#1c232c' : '#171d25';
  const bezelCol = kind === 'su35' ? '#20313e' : '#0f141a';
  const screenBg = '#04140c';
  ctx.fillStyle = baseBg;
  ctx.fillRect(0, 0, size, size);

  // 金属分区边框与铆钉
  ctx.strokeStyle = 'rgba(200, 220, 240, 0.14)';
  ctx.lineWidth = 2;
  ctx.strokeRect(4, 4, size - 8, size - 8);
  ctx.fillStyle = 'rgba(180, 205, 225, 0.28)';
  for (const sx of [12, 174, 338, 500]) {
    for (const sy of [14, 256, 498]) {
      ctx.beginPath();
      ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const drawMfdFrame = (x: number, y: number, w: number, h: number) => {
    ctx.fillStyle = bezelCol;
    ctx.fillRect(x - 10, y - 10, w + 20, h + 20);
    ctx.strokeStyle = '#445362';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x - 10, y - 10, w + 20, h + 20);
    ctx.fillStyle = screenBg;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = 'rgba(54, 255, 136, 0.55)';
    ctx.lineWidth = 2;
    ctx.strokeRect(x + 1, y + 1, w - 2, h - 2);

    ctx.fillStyle = '#33404e';
    for (let k = 0; k < 5; k++) {
      const bx = x + 16 + k * ((w - 32) / 4);
      const by = y + 24 + k * ((h - 48) / 4);
      ctx.fillRect(bx - 6, y - 9, 12, 6);
      ctx.fillRect(bx - 6, y + h + 3, 12, 6);
      ctx.fillRect(x - 9, by - 6, 6, 12);
      ctx.fillRect(x + w + 3, by - 6, 6, 12);
    }
  };

  // ==================== 左 MFD：战术雷达 FCR（全高大屏） ====================
  const lx = 20;
  const ly = 26;
  const lw = 152;
  const lh = 456;
  drawMfdFrame(lx, ly, lw, lh);

  const rcx = lx + lw * 0.5;
  const rcy = ly + lh * 0.86;
  ctx.save();
  ctx.beginPath();
  ctx.rect(lx + 2, ly + 2, lw - 4, lh - 4);
  ctx.clip();

  ctx.strokeStyle = 'rgba(54, 255, 136, 0.52)';
  ctx.lineWidth = 2;
  for (const rad of [84, 168, 252, 336]) {
    ctx.beginPath();
    ctx.arc(rcx, rcy, rad, -Math.PI * 0.82, -Math.PI * 0.18);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(rcx, rcy);
  ctx.lineTo(rcx - 120, ly + 42);
  ctx.moveTo(rcx, rcy);
  ctx.lineTo(rcx + 120, ly + 42);
  ctx.moveTo(rcx, rcy);
  ctx.lineTo(rcx, ly + 36);
  ctx.stroke();

  // 亮绿扫描束 + 锁定目标回波
  ctx.strokeStyle = '#48ff9c';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(rcx, rcy);
  ctx.lineTo(rcx + 48, ly + 48);
  ctx.stroke();

  ctx.fillStyle = '#ff5454';
  ctx.fillRect(rcx + 12, ly + 132, 14, 14);
  ctx.strokeStyle = '#ff5454';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(rcx + 19, ly + 146);
  ctx.lineTo(rcx + 10, ly + 186);
  ctx.stroke();
  ctx.fillStyle = '#36ff88';
  ctx.fillRect(rcx - 36, ly + 218, 11, 11);

  ctx.font = '700 18px ui-monospace, monospace';
  ctx.fillStyle = '#3eff92';
  ctx.fillText(kind === 'su35' ? 'IRBIS-E' : 'FCR RWS', lx + 8, ly + 28);
  ctx.fillStyle = '#5ee8ff';
  ctx.fillText('TWS 40NM', lx + 8, ly + lh - 18);
  ctx.restore();

  // ==================== 中央区：告警灯阵 + UFC + 备用姿态地平仪 ADI + 导航 HSD ====================
  const mx = 188;
  const mw = 136;

  // 顶排主告警灯
  const annuns = [
    { label: 'MSTR', col: '#ffae24', active: true },
    { label: 'TVC', col: '#36ff88', active: true },
    { label: 'L-AB', col: '#48d4ff', active: true },
    { label: 'R-AB', col: '#36ff88', active: false }
  ];
  for (let i = 0; i < annuns.length; i++) {
    const ax = mx + i * 34;
    const a = annuns[i]!;
    ctx.fillStyle = a.active ? a.col : '#162420';
    ctx.fillRect(ax, 18, 30, 30);
    ctx.strokeStyle = '#41505e';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ax, 18, 30, 30);
    ctx.font = '700 10px ui-monospace, monospace';
    ctx.fillStyle = a.active ? '#061014' : '#4a645a';
    ctx.fillText(a.label, ax + 2, 37);
  }

  // UFC / ICP 航电数字屏
  ctx.fillStyle = '#05160e';
  ctx.fillRect(mx, 58, mw, 76);
  ctx.strokeStyle = '#36ff88';
  ctx.lineWidth = 2;
  ctx.strokeRect(mx, 58, mw, 76);
  ctx.font = '700 16px ui-monospace, monospace';
  ctx.fillStyle = '#3eff92';
  ctx.fillText(kind === 'su35' ? 'KSU-35 OK' : kind === 'fa18_harv' ? 'HARV TVCS' : 'UFC CH-07', mx + 8, 86);
  ctx.fillStyle = '#4ad8ff';
  ctx.fillText('INS READY', mx + 8, 118);

  // 中央备用姿态地平仪（ADI）
  const adiCx = mx + mw * 0.5;
  const adiCy = 228;
  const adiR = 66;
  ctx.save();
  ctx.beginPath();
  ctx.arc(adiCx, adiCy, adiR, 0, Math.PI * 2);
  ctx.clip();
  ctx.fillStyle = '#1b72b4';
  ctx.fillRect(adiCx - adiR, adiCy - adiR, adiR * 2, adiR);
  ctx.fillStyle = '#704a29';
  ctx.fillRect(adiCx - adiR, adiCy, adiR * 2, adiR);
  ctx.strokeStyle = '#f2f7fc';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(adiCx - adiR, adiCy);
  ctx.lineTo(adiCx + adiR, adiCy);
  ctx.stroke();
  ctx.strokeStyle = '#ffbe30';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(adiCx - 26, adiCy);
  ctx.lineTo(adiCx - 8, adiCy);
  ctx.lineTo(adiCx, adiCy + 8);
  ctx.lineTo(adiCx + 8, adiCy);
  ctx.lineTo(adiCx + 26, adiCy);
  ctx.stroke();
  ctx.restore();
  ctx.strokeStyle = '#748494';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.arc(adiCx, adiCy, adiR, 0, Math.PI * 2);
  ctx.stroke();

  // 中央下方小型 HSD 导航 MFD
  drawMfdFrame(mx + 8, 322, mw - 16, 160);
  ctx.strokeStyle = '#4ad8ff';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(mx + mw * 0.5, 408, 44, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = '#36ff88';
  ctx.beginPath();
  ctx.moveTo(mx + mw * 0.5, 438);
  ctx.lineTo(mx + mw * 0.5, 366);
  ctx.lineTo(mx + mw * 0.5 + 28, 388);
  ctx.stroke();
  ctx.font = '700 14px ui-monospace, monospace';
  ctx.fillStyle = '#36ff88';
  ctx.fillText('HSD NAV', mx + 14, 344);

  // ==================== 右 MFD：发动机/矢量推力柱状图 + RWR 威胁告警圆 ====================
  const rx = 340;
  const ry = 26;
  const rw = 152;
  const rh = 456;
  drawMfdFrame(rx, ry, rw, rh);

  ctx.font = '700 18px ui-monospace, monospace';
  ctx.fillStyle = '#3eff92';
  ctx.fillText('ENG / TVC', rx + 8, ry + 28);

  const bars = [
    { label: 'RPM', val: 0.88, col: '#36ff88' },
    { label: 'EGT', val: 0.74, col: '#ffbe30' },
    { label: 'FUE', val: 0.80, col: '#4ad8ff' },
    { label: 'NOZ', val: 0.66, col: '#36ff88' }
  ];
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i]!;
    const bx = rx + 14 + i * 33;
    const by = ry + 52;
    const bh = 186;
    ctx.strokeStyle = 'rgba(54, 255, 136, 0.42)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, 20, bh);
    const fillH = bh * b.val;
    ctx.fillStyle = b.col;
    ctx.fillRect(bx + 2, by + bh - fillH, 16, fillH);
    ctx.font = '700 12px ui-monospace, monospace';
    ctx.fillStyle = '#9fe8c4';
    ctx.fillText(b.label, bx - 1, by + bh + 20);
  }

  // 右 MFD 下半部：RWR 雷达告警环
  const rwrX = rx + rw * 0.5;
  const rwrY = ry + 358;
  ctx.strokeStyle = 'rgba(54, 255, 136, 0.75)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(rwrX, rwrY, 54, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(rwrX, rwrY, 24, 0, Math.PI * 2);
  ctx.stroke();
  ctx.font = '700 16px ui-monospace, monospace';
  ctx.fillStyle = '#ff5454';
  ctx.fillText('29', rwrX + 18, rwrY - 18);
  ctx.fillStyle = '#3eff92';
  ctx.fillText('RWR', rwrX - 15, rwrY + 6);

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
 * 3D 座舱结构单 Pass 着色器（日光漫反射 + 金属铆钉高光 + 后视镜/IRST 蓝宝石镜面反射 + ACES）
 */
function createCockpitStructureMaterial(sunDir: Vector3): ShaderMaterial {
  return new ShaderMaterial({
    uniforms: {
      uSunDir: { value: sunDir.clone().normalize() },
      uSunColor: { value: new Color(0xfff4e0) },
      uAmbientSky: { value: new Color(0x76b4ec) },
      uAmbientGround: { value: new Color(0x283238) }
    },
    vertexShader: `
      attribute vec4 aColorMetal;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec4 vColorMetal;
      void main() {
        vColorMetal = aColorMetal;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientSky;
      uniform vec3 uAmbientGround;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec4 vColorMetal;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 N = normalize(vNormalW);
        vec3 L = normalize(uSunDir);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 baseCol = vColorMetal.rgb;
        float metal = vColorMetal.a;

        float ndl = max(dot(N, L), 0.0);
        float hemi = N.y * 0.5 + 0.5;
        vec3 ambient = mix(uAmbientGround, uAmbientSky, hemi) * (0.44 + 0.16 * metal);
        vec3 diffuse = uSunColor * (ndl * 0.88);

        vec3 H = normalize(L + V);
        float ndh = max(dot(N, H), 0.0);
        float h4 = ndh * ndh * ndh * ndh;
        float h16 = h4 * h4 * h4 * h4;
        float h64 = h16 * h16 * h16 * h16;
        float spec = mix(h16 * 0.22, h64 * 1.35, metal);

        vec3 mirrorRefl = vec3(0.0);
        if (metal > 0.82) {
          vec3 R = reflect(-V, N);
          float skyBand = smoothstep(-0.1, 0.65, R.y);
          mirrorRefl = mix(uAmbientGround * 0.6, uAmbientSky * 1.15, skyBand) * 0.58;
        }

        vec3 col = baseCol * (ambient + diffuse) + uSunColor * spec + mirrorRefl;
        col = acesToneMap(col * 1.04);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 3D 发光 MFD 仪表面板着色器（暗色金属框随日光变化，亮绿/青/琥珀色 MFD 符号清晰自发光）
 */
function createCockpitPanelMaterial(panelTex: CanvasTexture | null, sunDir: Vector3): ShaderMaterial {
  return new ShaderMaterial({
    uniforms: {
      uMap: { value: panelTex },
      uHasMap: { value: panelTex ? 1.0 : 0.0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uSunColor: { value: new Color(0xfff4e0) },
      uAmbientSky: { value: new Color(0x76b4ec) },
      uEmissiveBoost: { value: 0.45 }
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalW;
      void main() {
        vUv = uv;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform float uHasMap;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientSky;
      uniform float uEmissiveBoost;
      varying vec2 vUv;
      varying vec3 vNormalW;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec3 texCol = vec3(0.12, 0.16, 0.20);
        if (uHasMap > 0.5) {
          texCol = texture2D(uMap, vUv).rgb;
        }
        float maxC = max(texCol.r, max(texCol.g, texCol.b));
        float minC = min(texCol.r, min(texCol.g, texCol.b));
        float sat = maxC - minC;
        float emissiveMask = smoothstep(0.16, 0.44, sat) * smoothstep(0.20, 0.52, maxC);

        vec3 N = normalize(vNormalW);
        float ndl = max(dot(N, normalize(uSunDir)), 0.0);
        vec3 litPanel = texCol * (uAmbientSky * 0.36 + uSunColor * (ndl * 0.56) + vec3(0.18));
        vec3 glowing = texCol * (1.35 + uEmissiveBoost * 0.5);

        vec3 col = mix(litPanel, glowing, emissiveMask);
        col = acesToneMap(col * 1.05);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 光学 HUD 组合器衍射玻璃着色器（极轻透浅绿光学镀膜与边缘折射高光，绝不削弱 2D HUD 绿字对比度）
 */
function createHudCombinerGlassMaterial(sunDir: Vector3): ShaderMaterial {
  return new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
    uniforms: {
      uSunDir: { value: sunDir.clone().normalize() },
      uSunColor: { value: new Color(0xfff4e0) }
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vUv = uv;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      ${ACES_TONEMAP_GLSL}

      void main() {
        vec2 p = vUv * 2.0 - 1.0;
        float edgeDist = max(abs(p.x), abs(p.y));
        float borderRim = smoothstep(0.88, 0.995, edgeDist);

        vec3 N = normalize(vNormalW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float f = 1.0 - abs(dot(N, V));
        float fresnel = f * f;

        vec3 H = normalize(normalize(uSunDir) + V);
        float ndh = abs(dot(N, H));
        float h8 = pow(ndh, 8.0);

        vec3 glassGreen = vec3(0.18, 0.92, 0.56);
        vec3 col = glassGreen * (0.30 + borderRim * 1.15 + fresnel * 0.42) + uSunColor * (h8 * 0.22);
        col = acesToneMap(col);

        float alpha = clamp(0.035 + fresnel * 0.055 + borderRim * 0.24, 0.0, 0.30);
        gl_FragColor = vec4(col, alpha);
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * 构建精确针孔透视校准的 DCS 级三机型 3D 驾驶舱（总计仅 3 DC，外部视角 0 DC）：
 * 相机基准：eye = (0, 0.98*s, -2.52*s), FOV = 56° (tan28° = 0.5317)
 * - 三联发光 MFD 面板（DC #2）：精准落在屏幕底部 21% 区域（yScreen ∈ [0.785, 1.0]），完整可见且零遮挡 2D HUD 俯仰梯/FPM/刻度尺；
 * - 斜坡防眩光罩与 HUD 底座：精准位于 yScreen ≈ 0.75，自然托起光学组合器玻璃；
 * - 光学 HUD 组合器玻璃（DC #3）：精准框住 2D 俯仰梯外圈（xScreen ∈ [0.36, 0.64], yScreen ∈ [0.33, 0.70]）；
 * - 差异化风挡拱框与后视镜：推至屏幕最外沿（顶部 yScreen ≈ 0.035，左右 xScreen ≈ 0.09/0.91），视野通透、厚重感与压迫感拉满；
 * - Su-35 专属右偏 OLS-35 红外光电球（IRST）：清晰立于防眩光罩右前方（xScreen ≈ 0.60, yScreen ≈ 0.67）。
 */
export function createDetailedCockpitRig(
  kind: AirframeKind,
  sunDir: Vector3,
  maxAnisotropy = 4
): CockpitRig {
  const scale = kind === 'su35' ? 1.28 : kind === 'fa18_harv' ? 1.1 : 1.0;
  const group = new Group();
  group.visible = false;

  const isSu35 = kind === 'su35';
  const isHarv = kind === 'fa18_harv';

  const glareCol = isSu35 ? 0x222d36 : 0x161b22;
  const tubCol = isSu35 ? 0x3b586c : isHarv ? 0x232a33 : 0x1d232b;
  const bowCol = isSu35 ? 0x2a3846 : 0x1b212a;
  const metalTrim = 0x5d6c7a;
  const mirrorGlass = 0x9ec8e4;

  const parts: StaticGeoPart[] = [];

  // ==================== 1. 斜坡防眩光罩 + 中央 HUD 光学基座 + 侧壁控制台 ====================
  // 防眩光罩（位于 z=-3.42*s，顶面 y=0.758*s -> yScreen=0.735，严格压在屏幕底 25% 边界）
  parts.push({
    geometry: new BoxGeometry(1.16 * scale, 0.036 * scale, 0.44 * scale),
    matrix: makeTransform(0, 0.742 * scale, -3.44 * scale, 0.08, 0, 0),
    color: glareCol,
    metalness: 0.1
  });
  // 左右护耳斜坡翼缘与驾驶舱左右侧台边框（落于宽屏最外沿，增强半包围驾驶舱沉浸感）
  for (const side of [-1, 1]) {
    parts.push({
      geometry: new BoxGeometry(0.28 * scale, 0.044 * scale, 0.56 * scale),
      matrix: makeTransform(side * 0.66 * scale, 0.705 * scale, -3.36 * scale, 0.06, 0, -side * 0.24),
      color: glareCol,
      metalness: 0.12
    });
    parts.push({
      geometry: new BoxGeometry(0.16 * scale, 0.26 * scale, 0.92 * scale),
      matrix: makeTransform(side * 0.74 * scale, 0.60 * scale, -3.02 * scale, 0, 0, -side * 0.14),
      color: tubCol,
      metalness: 0.16
    });
    parts.push({
      geometry: new BoxGeometry(0.045 * scale, 0.026 * scale, 0.88 * scale),
      matrix: makeTransform(side * 0.67 * scale, 0.735 * scale, -3.00 * scale),
      color: metalTrim,
      metalness: 0.65
    });
  }

  // 中央 HUD 投影光学透镜基座（紧贴防眩光罩上沿）
  parts.push({
    geometry: new BoxGeometry(0.25 * scale, 0.036 * scale, 0.20 * scale),
    matrix: makeTransform(0, 0.766 * scale, -3.40 * scale, 0.05, 0, 0),
    color: 0x202832,
    metalness: 0.35
  });
  parts.push({
    geometry: new CylinderGeometry(0.062 * scale, 0.066 * scale, 0.016 * scale, 14),
    matrix: makeTransform(0, 0.786 * scale, -3.40 * scale),
    color: 0x165240,
    metalness: 0.88
  });

  // HUD 组合器超细金属支臂（z=-3.40*s，精准框住 2D 俯仰梯外沿，绝不挡刻度尺）
  const hudHalfW = (isHarv ? 0.275 : 0.265) * scale;
  for (const side of [-1, 1]) {
    parts.push({
      geometry: new BoxGeometry(0.01 * scale, 0.34 * scale, 0.016 * scale),
      matrix: makeTransform(side * hudHalfW, 0.955 * scale, -3.40 * scale, -0.32, 0, side * 0.025),
      color: metalTrim,
      metalness: 0.64
    });
  }
  if (kind === 'f16') {
    for (const side of [-1, 1]) {
      parts.push({
        geometry: new BoxGeometry(0.024 * scale, 0.038 * scale, 0.034 * scale),
        matrix: makeTransform(side * hudHalfW, 0.79 * scale, -3.45 * scale),
        color: 0x2b3642,
        metalness: 0.45
      });
    }
  } else {
    parts.push({
      geometry: new BoxGeometry(hudHalfW * 2.02, 0.01 * scale, 0.015 * scale),
      matrix: makeTransform(0, 1.12 * scale, -3.35 * scale),
      color: metalTrim,
      metalness: 0.58
    });
  }

  // ==================== 2. 三机型差异化风挡拱框、金属铆钉与后视镜（精准落于视野最外沿） ====================
  if (kind === 'f16') {
    // F-16 一体无框气泡盖：极开阔视野 + 最外沿流线斜导轨 + 顶角小圆后视镜
    for (const side of [-1, 1]) {
      parts.push({
        geometry: new BoxGeometry(0.026 * scale, 0.56 * scale, 0.038 * scale),
        matrix: makeTransform(side * 0.88 * scale, 1.04 * scale, -3.32 * scale, -0.24, 0, side * 0.28),
        color: bowCol,
        metalness: 0.32
      });
      parts.push({
        geometry: new BoxGeometry(0.084 * scale, 0.044 * scale, 0.018 * scale),
        matrix: makeTransform(side * 0.66 * scale, 1.37 * scale, -3.38 * scale, 0.08, -side * 0.36, -side * 0.14),
        color: bowCol,
        metalness: 0.28
      });
      parts.push({
        geometry: new BoxGeometry(0.072 * scale, 0.034 * scale, 0.008 * scale),
        matrix: makeTransform(side * 0.658 * scale, 1.37 * scale, -3.37 * scale, 0.08, -side * 0.36, -side * 0.14),
        color: mirrorGlass,
        metalness: 0.92
      });
    }
  } else {
    // F/A-18 HARV（双斜柱风挡 + 拱框）与 Su-35（厚重俄系拱框 + 顶置三联后视镜）
    // 前移至 z=-3.46*s，顶弧紧贴屏幕最上沿 yScreen≈0.035，绝不压黑天空主视界！
    const bowThickness = isSu35 ? 0.028 * scale : 0.022 * scale;
    const archTopY = 1.445 * scale;
    const archZ = -3.46 * scale;
    const archRx = 0.90 * scale;
    const archRy = 0.52 * scale;
    const archCy = archTopY - archRy;
    const archSegs = 9;

    for (let i = 0; i < archSegs; i++) {
      const a0 = -Math.PI * 0.44 + (i / archSegs) * Math.PI * 0.88;
      const a1 = -Math.PI * 0.44 + ((i + 1) / archSegs) * Math.PI * 0.88;
      const am = (a0 + a1) * 0.5;
      const x0 = Math.sin(a0) * archRx;
      const y0 = archCy + Math.cos(a0) * archRy;
      const x1 = Math.sin(a1) * archRx;
      const y1 = archCy + Math.cos(a1) * archRy;
      const segLen = Math.hypot(x1 - x0, y1 - y0) + 0.014 * scale;
      const rz = Math.atan2(y1 - y0, x1 - x0);
      parts.push({
        geometry: new BoxGeometry(segLen, bowThickness, 0.042 * scale),
        matrix: makeTransform((x0 + x1) * 0.5, (y0 + y1) * 0.5, archZ, 0, 0, rz),
        color: bowCol,
        metalness: 0.36
      });
      parts.push({
        geometry: new BoxGeometry(0.015 * scale, 0.015 * scale, 0.046 * scale),
        matrix: makeTransform(Math.sin(am) * archRx, archCy + Math.cos(am) * archRy, archZ),
        color: metalTrim,
        metalness: 0.72
      });
    }

    // 左右斜风挡柱（落于屏幕最外侧 9%~91% 处，零遮挡刻度尺）
    for (const side of [-1, 1]) {
      parts.push({
        geometry: new BoxGeometry(bowThickness * 0.92, 0.58 * scale, 0.04 * scale),
        matrix: makeTransform(
          side * 0.82 * scale,
          1.01 * scale,
          -3.48 * scale,
          -0.28,
          0,
          side * 0.24
        ),
        color: bowCol,
        metalness: 0.34
      });
      // 左右上角后视镜（紧贴拱框内侧，避开顶栏与航向带）
      parts.push({
        geometry: new BoxGeometry(0.095 * scale, 0.046 * scale, 0.02 * scale),
        matrix: makeTransform(side * 0.56 * scale, 1.35 * scale, archZ + 0.04 * scale, 0.12, -side * 0.30, -side * 0.18),
        color: bowCol,
        metalness: 0.28
      });
      parts.push({
        geometry: new BoxGeometry(0.082 * scale, 0.036 * scale, 0.008 * scale),
        matrix: makeTransform(side * 0.558 * scale, 1.35 * scale, archZ + 0.05 * scale, 0.12, -side * 0.30, -side * 0.18),
        color: mirrorGlass,
        metalness: 0.92
      });
    }

    if (isSu35) {
      // Su-35 中央顶置后视镜（紧贴顶拱，位于屏幕最上沿 6% 处）
      parts.push({
        geometry: new BoxGeometry(0.11 * scale, 0.042 * scale, 0.02 * scale),
        matrix: makeTransform(0, 1.405 * scale, archZ + 0.04 * scale, 0.14, 0, 0),
        color: bowCol,
        metalness: 0.28
      });
      parts.push({
        geometry: new BoxGeometry(0.096 * scale, 0.032 * scale, 0.008 * scale),
        matrix: makeTransform(0, 1.405 * scale, archZ + 0.05 * scale, 0.14, 0, 0),
        color: mirrorGlass,
        metalness: 0.92
      });
    }
  }

  // ==================== 3. 前视机头轮廓延伸感 + Su-35 标志性右偏 OLS-35 IRST 光电球 ====================
  const noseCol = isSu35 ? 0x5d768c : isHarv ? 0xd2dce6 : 0x5c6976;
  parts.push({
    geometry: new CylinderGeometry(0.14 * scale, 0.44 * scale, 2.4 * scale, 10, 1, false, -Math.PI * 0.5, Math.PI),
    matrix: makeTransform(0, 0.36 * scale, -5.05 * scale, -Math.PI / 2 - 0.04, 0, 0),
    color: noseCol,
    metalness: 0.24
  });
  parts.push({
    geometry: new CylinderGeometry(0.009 * scale, 0.018 * scale, 0.85 * scale, 6),
    matrix: makeTransform(0, 0.40 * scale, -6.5 * scale, Math.PI / 2, 0, 0),
    color: metalTrim,
    metalness: 0.72
  });

  if (isSu35) {
    // OLS-35 右偏光电球（位于防眩光罩右前缘，xScreen≈0.61, yScreen≈0.67，辨识度极强且零遮挡中心 HUD）
    parts.push({
      geometry: new CylinderGeometry(0.068 * scale, 0.094 * scale, 0.16 * scale, 10),
      matrix: makeTransform(0.28 * scale, 0.70 * scale, -3.72 * scale, 0.20, 0, 0),
      color: 0x3b4d5c,
      metalness: 0.32
    });
    parts.push({
      geometry: new SphereGeometry(0.072 * scale, 12, 10),
      matrix: makeTransform(0.28 * scale, 0.785 * scale, -3.73 * scale),
      color: 0x203e56,
      metalness: 0.94
    });
    parts.push({
      geometry: new CylinderGeometry(0.074 * scale, 0.074 * scale, 0.018 * scale, 12),
      matrix: makeTransform(0.28 * scale, 0.755 * scale, -3.73 * scale),
      color: 0x728494,
      metalness: 0.76
    });
  }

  // 仪表台背面遮光底座（紧贴 MFD 面板背后，绝不挡住发光 MFD 屏幕）
  parts.push({
    geometry: new BoxGeometry(1.18 * scale, 0.24 * scale, 0.24 * scale),
    matrix: makeTransform(0, 0.61 * scale, -3.48 * scale),
    color: tubCol,
    metalness: 0.14
  });

  const frameGeo = mergeStaticGeometries(parts, true);
  const structureMat = createCockpitStructureMaterial(sunDir);
  const frameMesh = new Mesh(frameGeo, structureMat);
  group.add(frameMesh);

  // ==================== 4. 发光三联 MFD 仪表面板（DC #2，严格落于屏幕底部 21% 区域） ====================
  const panelTex = createCockpitPanelTexture(kind, maxAnisotropy);
  const panelGeo = new PlaneGeometry(0.96 * scale, 0.19 * scale);
  const panelMat = createCockpitPanelMaterial(panelTex, sunDir);
  const panelMesh = new Mesh(panelGeo, panelMat);
  panelMesh.position.set(0, 0.635 * scale, -3.32 * scale);
  panelMesh.rotation.x = -0.16;
  group.add(panelMesh);

  // ==================== 5. 半透明浅绿光学镀膜 HUD 组合器玻璃（DC #3） ====================
  const hudGlassGeo = new PlaneGeometry(hudHalfW * 1.94, 0.33 * scale);
  const hudGlassMat = createHudCombinerGlassMaterial(sunDir);
  const hudGlassMesh = new Mesh(hudGlassGeo, hudGlassMat);
  hudGlassMesh.position.set(0, 0.955 * scale, -3.40 * scale);
  hudGlassMesh.rotation.x = -0.32;
  hudGlassMesh.renderOrder = 22;
  group.add(hudGlassMesh);

  return {
    group,
    frameMesh,
    panelMesh,
    hudGlassMesh,
    structureMat,
    panelMat,
    hudGlassMat,
    kind,
    hasIrstBall: isSu35
  };
}
