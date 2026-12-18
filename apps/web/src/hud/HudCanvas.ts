import type { FidelityTag } from '@aerovec/core';
import type { AirframeKind, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';
import type { TacticalState } from '../tactical/MissionDirector.js';
import {
  fidelityFromCode,
  modeFromCode,
  TF_CUSTOM_FCS_ACTIVE,
  TF_F_AB_MASK,
  TF_F_AGL,
  TF_F_AIRSPEED,
  TF_F_ALPHA,
  TF_F_ALT,
  TF_F_BETA,
  TF_F_FIDELITY,
  TF_F_FUEL,
  TF_F_FUEL_MAX,
  TF_F_GEAR_CONTACT,
  TF_F_GEAR_DEPLOYED,
  TF_F_GROSS_THRUST,
  TF_F_MACH,
  TF_F_MODE,
  TF_F_NOZZLE_0,
  TF_F_NOZZLE_1,
  TF_F_NOZZLE_2,
  TF_F_NOZZLE_3,
  TF_F_NOZZLE_COUNT,
  TF_F_NZ,
  TF_F_Q0,
  TF_F_Q1,
  TF_F_Q2,
  TF_F_Q3,
  TF_F_STORES_MASK,
  TF_F_THROTTLE,
  TF_F_VEL_D,
  TF_L_WEIGHT,
  TF_PROTECTIVE_SLOWMO,
  TF_SEQ,
  TF_SIM_SPEED_RATIO,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_BURNING,
  V_FLAG_CPA_REACHED,
  V_FLAG_GUIDANCE,
  V_FLAG_MOUNTED,
  V_FLAG_ON_RAIL,
  V_OFF_BEST_CPA,
  V_OFF_FLAGS,
  V_OFF_MACH,
  V_OFF_RANGE,
  VEHICLE_BLOCK_STRIDE
} from '../worker/simProtocol.js';

const RAD2DEG = 180 / Math.PI;
const NEG_PITCH_DASH: readonly number[] = [5, 4];
const SOLID_DASH: readonly number[] = [];

// 预分配常量标签查找表（彻底消除热循环临时字符串分配）
const PITCH_LABELS: readonly string[] = Array.from({ length: 91 }, (_, i) => String(i));
const HDG_CARDINALS: readonly string[] = Array.from({ length: 36 }, (_, i) =>
  i === 0 ? 'N' : i === 9 ? 'E' : i === 18 ? 'S' : i === 27 ? 'W' : i < 10 ? `0${i}` : `${i}`
);
const HDG_3DIGIT: readonly string[] = Array.from({ length: 360 }, (_, i) =>
  String(i).padStart(3, '0')
);

const HUD_GREEN = '#32ff80';
const HUD_GREEN_SOFT = 'rgba(50, 255, 128, 0.56)';
const HUD_OUTLINE = 'rgba(3, 14, 8, 0.62)';
const HUD_BACKDROP = 'rgba(5, 11, 15, 0.42)';
const HUD_PANEL_BG = 'rgba(6, 12, 16, 0.68)';
const HUD_AMBER = '#f5a623';
const HUD_RED = '#ff5252';
const HUD_CYAN = '#4cd3f2';

export interface FidelityBadgeStyle {
  readonly labelZh: string;
  readonly labelEn: string;
  readonly bg: string;
  readonly border: string;
  readonly text: string;
}

const FIDELITY_BADGE_STYLES: Readonly<Record<FidelityTag, FidelityBadgeStyle>> = {
  wind_tunnel: {
    labelZh: '风洞真值',
    labelEn: 'WIND TUNNEL',
    bg: 'rgba(8, 17, 14, 0.78)',
    border: '#2dd488',
    text: '#c8fce0'
  },
  synthetic_extension: {
    labelZh: '合成数据',
    labelEn: 'SYNTHETIC',
    bg: 'rgba(24, 16, 6, 0.84)',
    border: '#f0a429',
    text: '#ffebc2'
  },
  illustrative: {
    labelZh: '示意模型',
    labelEn: 'ILLUSTRATIVE',
    bg: 'rgba(18, 13, 28, 0.82)',
    border: '#b287f5',
    text: '#eaddff'
  },
  parametric_open: {
    labelZh: '公开参数',
    labelEn: 'PARAMETRIC',
    bg: 'rgba(8, 18, 26, 0.8)',
    border: '#4cc9e8',
    text: '#d6f5fd'
  },
  placeholder: {
    labelZh: '占位数据',
    labelEn: 'PLACEHOLDER',
    bg: 'rgba(14, 19, 24, 0.78)',
    border: '#8ea1b2',
    text: '#dce6ef'
  }
};

export function getFidelityBadgeStyle(tag: FidelityTag): FidelityBadgeStyle {
  return FIDELITY_BADGE_STYLES[tag] ?? FIDELITY_BADGE_STYLES.placeholder;
}

export interface HudAdaptivePolicy {
  /** HUD 最小重绘间隔（ms）：流畅设备 0ms (60Hz)，重度节流下自动错峰，避免 2D 合成阻塞 3D */
  readonly minIntervalMs: number;
  /** HUD 像素缩放系数（0.65 ~ 1.0），重度节流下降低全屏透明纹理上传带宽 */
  readonly pixelScale: number;
}

/**
 * 纯函数计算 HUD 自适应合成策略：
 * 在高帧率下零降频零缩放；在低配 Android / 4x CPU 节流下自动降低 2D 纹理重绘频率与像素数，
 * 让浏览器合成器在非重绘帧直接复用 GPU 缓存纹理，大幅解放 3D 视景帧率。
 */
export function computeHudAdaptivePolicy(frameIntervalEmaMs: number): HudAdaptivePolicy {
  if (!Number.isFinite(frameIntervalEmaMs) || frameIntervalEmaMs <= 26) {
    return { minIntervalMs: 0, pixelScale: 1.0 };
  }
  if (frameIntervalEmaMs <= 48) {
    return { minIntervalMs: 32, pixelScale: 0.85 };
  }
  if (frameIntervalEmaMs <= 85) {
    return { minIntervalMs: 75, pixelScale: 0.7 };
  }
  return { minIntervalMs: 115, pixelScale: 0.65 };
}

export interface TvcIndicatorState {
  readonly dotX: number;
  readonly dotY: number;
  readonly label: string;
}

export function computeTvcIndicatorState(
  airframeKind: AirframeKind | undefined,
  nCount: number,
  n0Deg: number,
  n1Deg: number,
  n2Deg: number,
  n3Deg: number
): TvcIndicatorState {
  if (airframeKind === 'su35' && nCount >= 2) {
    return {
      dotX: Math.max(-1, Math.min(1, ((n0Deg - n1Deg) * 0.5) / 18)),
      dotY: Math.max(-1, Math.min(1, ((n0Deg + n1Deg) * 0.5) / 18)),
      label: `TVC L${n0Deg.toFixed(0)}° R${n1Deg.toFixed(0)}°`
    };
  }
  if (airframeKind === 'fa18_harv' && nCount >= 4) {
    const pitchAvg = (n0Deg + n2Deg) * 0.5;
    const yawAvg = (n1Deg + n3Deg) * 0.5;
    return {
      dotX: Math.max(-1, Math.min(1, -yawAvg / 22)),
      dotY: Math.max(-1, Math.min(1, pitchAvg / 22)),
      label: `TVCS P${pitchAvg.toFixed(0)}° Y${yawAvg.toFixed(0)}°`
    };
  }
  return {
    dotX: Math.max(-1, Math.min(1, -n1Deg / 20)),
    dotY: Math.max(-1, Math.min(1, n0Deg / 20)),
    label: `AVEN P${n0Deg.toFixed(0)}° Y${n1Deg.toFixed(0)}°`
  };
}

export function computeFpmScreenOffset(
  alphaDeg: number,
  betaDeg: number,
  pxPerDeg: number,
  ladderR: number
): { readonly dx: number; readonly dy: number } {
  const maxX = ladderR * 0.9;
  const maxY = ladderR * 0.85;
  return {
    dx: Math.max(-maxX, Math.min(maxX, betaDeg * pxPerDeg)),
    dy: Math.max(-maxY, Math.min(maxY, alphaDeg * pxPerDeg))
  };
}

function strokeOutlined(ctx: CanvasRenderingContext2D, color: string, lineWidth: number): void {
  ctx.strokeStyle = HUD_OUTLINE;
  ctx.lineWidth = lineWidth + 1.5;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
}

interface HudLayout {
  compact: boolean;
  cx: number;
  cy: number;
  ladderR: number;
  pxPerDeg: number;
  halfW: number;
  topTapeY: number;
  hdgW: number;
  leftX: number;
  rightX: number;
  boxW: number;
  tapeH: number;
  lh: number;
  baseLw: number;
}

/**
 * 极简高性能 Canvas 2D DCS 衍射平显 HUD：
 * - 零全屏离屏 drawImage 拷贝（直接单批矢量绘制静态框与标尺，避免 3.7MB RGBA 纹理 Blit 回压）；
 * - 接入自适应合成解耦策略（高算力 60Hz 全锐度；低配/4x 节流下自动错峰重绘，非重绘帧零脏纹理）；
 * - 集成 3D->2D 实时目标锁定框（TD Box）、离轴指向箭、DLZ 动态发射区与机载主告警。
 */
export class HudCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private width = 1280;
  private height = 720;
  private baseDpr = 1;
  private effectiveDpr = 1;
  private visible = true;
  private touchControlsActive = false;

  private lastRenderedSeq = -1;
  private lastDrawWallMs = 0;
  private minIntervalMs = 0;
  private pixelScale = 1.0;
  private lastPolicyAdjustMs = 0;
  private dirty = true;

  private cachedBannerKey = '';
  private cachedBannerWidth = 156;
  private cachedSubKey = '';
  private cachedSubWidth = 110;
  private layout: HudLayout;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    // 禁止 desynchronized:true：Android Chromium/Edge 硬件叠层下会丢失透明通道并把清屏像素渲染成不透明纯黑，遮挡底层 WebGL 3D 视景
    const context = canvas.getContext('2d', { alpha: true });
    if (!context) {
      throw new Error('Failed to initialize 2D context for HudCanvas');
    }
    this.ctx = context;
    this.layout = this.computeLayout(1280, 720);
    this.resize(canvas.clientWidth || 1280, canvas.clientHeight || 720);
  }

  private computeLayout(W: number, H: number): HudLayout {
    const compact = H < 460 || W < 820;
    const cx = W * 0.5;
    const cy = H * 0.5;
    const ladderR = Math.min(W * 0.2, H * (compact ? 0.27 : 0.28));
    const pxPerDeg = ladderR / 18;
    const halfW = compact ? 40 : 54;
    const topTapeY = compact ? 52 : 62;
    const hdgW = compact ? 184 : 244;
    const boxW = compact ? 70 : 84;
    const tapeH = compact ? 116 : 172;
    const leftX = compact ? Math.max(14, cx - ladderR - 90) : Math.max(26, cx - ladderR - 134);
    const rightX = compact
      ? Math.min(W - boxW - 14, cx + ladderR + 20)
      : Math.min(W - boxW - 26, cx + ladderR + 50);
    const lh = compact ? 14 : 17;
    const baseLw = compact ? 1.25 : 1.55;
    return { compact, cx, cy, ladderR, pxPerDeg, halfW, topTapeY, hdgW, leftX, rightX, boxW, tapeH, lh, baseLw };
  }

  public updateAdaptivePolicy(frameIntervalEmaMs: number, nowMs: number): void {
    if (nowMs - this.lastPolicyAdjustMs < 400) return;
    const next = computeHudAdaptivePolicy(frameIntervalEmaMs);
    this.minIntervalMs = next.minIntervalMs;
    if (Math.abs(next.pixelScale - this.pixelScale) >= 0.1) {
      this.lastPolicyAdjustMs = nowMs;
      this.pixelScale = next.pixelScale;
      this.applyCanvasBufferSize();
    }
  }

  private applyCanvasBufferSize(): void {
    const nextDpr = Math.max(0.6, Number((this.baseDpr * this.pixelScale).toFixed(2)));
    if (Math.abs(nextDpr - this.effectiveDpr) >= 0.04 || this.canvas.width === 0) {
      this.effectiveDpr = nextDpr;
      this.canvas.width = Math.max(1, Math.round(this.width * this.effectiveDpr));
      this.canvas.height = Math.max(1, Math.round(this.height * this.effectiveDpr));
      this.dirty = true;
    }
  }

  public setVisible(visible: boolean): void {
    if (this.visible === visible) return;
    this.visible = visible;
    this.dirty = true;
    if (!visible) {
      this.ctx.setTransform(this.effectiveDpr, 0, 0, this.effectiveDpr, 0, 0);
      this.ctx.clearRect(0, 0, this.width, this.height);
    }
  }

  public setTouchControlsActive(active: boolean): void {
    if (this.touchControlsActive === active) return;
    this.touchControlsActive = active;
    this.dirty = true;
  }

  public resize(cssWidth: number, cssHeight: number): void {
    if (cssWidth <= 0 || cssHeight <= 0) return;
    const isCompact = cssWidth <= 980 || cssHeight <= 520;
    this.baseDpr = isCompact ? 1.0 : Math.min(window.devicePixelRatio || 1, 1.25);
    this.width = cssWidth;
    this.height = cssHeight;
    this.effectiveDpr = Math.max(0.6, Number((this.baseDpr * this.pixelScale).toFixed(2)));
    this.canvas.width = Math.max(1, Math.round(cssWidth * this.effectiveDpr));
    this.canvas.height = Math.max(1, Math.round(cssHeight * this.effectiveDpr));
    this.layout = this.computeLayout(cssWidth, cssHeight);
    this.cachedBannerKey = '';
    this.cachedSubKey = '';
    this.dirty = true;
  }

  private drawStaticChrome(ctx: CanvasRenderingContext2D, L: HudLayout): void {
    const hdgHalf = L.hdgW * 0.5;
    // 批量暗透底条（单 fillStyle）
    ctx.fillStyle = HUD_BACKDROP;
    ctx.fillRect(L.cx - hdgHalf - 4, L.topTapeY - 22, L.hdgW + 8, 23);
    ctx.fillRect(L.leftX - 4, L.cy - 35, L.boxW + 8, 17);
    ctx.fillRect(L.leftX - 4, L.cy + 16, L.boxW + 10, L.lh * 3 + 6);
    ctx.fillRect(L.rightX - 4, L.cy + 16, L.boxW + 10, L.lh * 3 + 6);

    // 批量读数框底色
    ctx.fillStyle = HUD_PANEL_BG;
    ctx.fillRect(L.cx - 22, L.topTapeY + 4, 44, 17);
    ctx.fillRect(L.leftX, L.cy - 15, L.boxW, 30);
    ctx.fillRect(L.rightX, L.cy - 15, L.boxW, 30);

    // 读数框边框 + 固定机头水线 (-W-) 单次路径批处理
    ctx.beginPath();
    ctx.rect(L.cx - 22, L.topTapeY + 4, 44, 17);
    ctx.rect(L.leftX, L.cy - 15, L.boxW, 30);
    ctx.rect(L.rightX, L.cy - 15, L.boxW, 30);
    ctx.moveTo(L.cx - 17, L.cy);
    ctx.lineTo(L.cx - 6.5, L.cy);
    ctx.lineTo(L.cx - 3.2, L.cy + 4.5);
    ctx.lineTo(L.cx, L.cy);
    ctx.lineTo(L.cx + 3.2, L.cy + 4.5);
    ctx.lineTo(L.cx + 6.5, L.cy);
    ctx.lineTo(L.cx + 17, L.cy);
    ctx.strokeStyle = HUD_GREEN;
    ctx.lineWidth = L.baseLw;
    ctx.stroke();

    // 左右标尺竖线与刻度
    ctx.beginPath();
    const lBarX = L.leftX + L.boxW + 5;
    const rBarX = L.rightX - 5;
    ctx.moveTo(lBarX, L.cy - L.tapeH * 0.5);
    ctx.lineTo(lBarX, L.cy + L.tapeH * 0.5);
    ctx.moveTo(rBarX, L.cy - L.tapeH * 0.5);
    ctx.lineTo(rBarX, L.cy + L.tapeH * 0.5);
    for (let k = -2; k <= 2; k++) {
      const ty = L.cy + k * (L.tapeH * 0.22);
      ctx.moveTo(lBarX, ty);
      ctx.lineTo(lBarX - 5, ty);
      ctx.moveTo(rBarX, ty);
      ctx.lineTo(rBarX + 5, ty);
    }
    ctx.strokeStyle = HUD_GREEN_SOFT;
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }

  public render(
    frame: Float64Array | null,
    meta: ScenarioRuntimeMeta | null,
    tactical?: TacticalState | null,
    nowMs = performance.now()
  ): boolean {
    if (!this.visible) return false;
    if (!frame) {
      if (this.dirty) {
        this.ctx.setTransform(this.effectiveDpr, 0, 0, this.effectiveDpr, 0, 0);
        this.ctx.clearRect(0, 0, this.width, this.height);
        this.dirty = false;
      }
      return false;
    }

    const seq = frame[TF_SEQ]!;
    if (seq === this.lastRenderedSeq && !this.dirty) {
      return false;
    }
    // 重度负载错峰门控：非重绘帧保持 Canvas 干净，合成器直接复用已上传纹理
    if (!this.dirty && this.minIntervalMs > 0 && nowMs - this.lastDrawWallMs < this.minIntervalMs) {
      return false;
    }
    this.lastRenderedSeq = seq;
    this.lastDrawWallMs = nowMs;
    this.dirty = false;

    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    const L = this.layout;
    ctx.setTransform(this.effectiveDpr, 0, 0, this.effectiveDpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.setLineDash(SOLID_DASH as number[]);

    // 直接矢量绘制静态边框与水线（零全屏离屏 Blit 开销）
    this.drawStaticChrome(ctx, L);

    const q0 = frame[TF_F_Q0]!;
    const q1 = frame[TF_F_Q1]!;
    const q2 = frame[TF_F_Q2]!;
    const q3 = frame[TF_F_Q3]!;
    const phi = Math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2));
    const sinTheta = Math.max(-1, Math.min(1, 2 * (q0 * q2 - q3 * q1)));
    const theta = Math.asin(sinTheta);
    let psi = Math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3));
    if (psi < 0) psi += Math.PI * 2;

    const airspeed = frame[TF_F_AIRSPEED]!;
    const mach = frame[TF_F_MACH]!;
    const altM = frame[TF_F_ALT]!;
    const aglM = frame[TF_F_AGL]!;
    const alphaDeg = frame[TF_F_ALPHA]! * RAD2DEG;
    const betaDeg = frame[TF_F_BETA]! * RAD2DEG;
    const nzG = frame[TF_F_NZ]!;
    const vsiMS = -frame[TF_F_VEL_D]!;
    const throttle = frame[TF_F_THROTTLE]!;
    const abLit = Math.round(frame[TF_F_AB_MASK]!) !== 0;
    const thrustKn = frame[TF_F_GROSS_THRUST]! / 1000;
    const fuelKg = frame[TF_F_FUEL]!;
    const fuelMaxKg = Math.max(1, frame[TF_F_FUEL_MAX]!);
    const fidelity = fidelityFromCode(frame[TF_F_FIDELITY]!);
    const mode = modeFromCode(frame[TF_F_MODE]!);
    const tableWeight = frame[TF_L_WEIGHT]!;

    // ==================== 1. 中央衍射俯仰梯 ====================
    const thetaDeg = theta * RAD2DEG;
    const minPitch = Math.max(-90, Math.floor((thetaDeg - 22) / 5) * 5);
    const maxPitch = Math.min(90, Math.ceil((thetaDeg + 22) / 5) * 5);
    const gap = 20;

    ctx.save();
    ctx.beginPath();
    ctx.rect(L.cx - L.ladderR * 1.15, L.cy - L.ladderR * 0.92, L.ladderR * 2.3, L.ladderR * 1.84);
    ctx.clip();
    ctx.translate(L.cx, L.cy);
    ctx.rotate(-phi);

    ctx.beginPath();
    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg <= 0) continue;
      const y = (thetaDeg - deg) * L.pxPerDeg;
      ctx.moveTo(-L.halfW, y + 5);
      ctx.lineTo(-L.halfW, y);
      ctx.lineTo(-gap, y);
      ctx.moveTo(gap, y);
      ctx.lineTo(L.halfW, y);
      ctx.lineTo(L.halfW, y + 5);
    }
    strokeOutlined(ctx, HUD_GREEN, L.baseLw);

    ctx.setLineDash(NEG_PITCH_DASH as number[]);
    ctx.beginPath();
    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg >= 0) continue;
      const y = (thetaDeg - deg) * L.pxPerDeg;
      ctx.moveTo(-L.halfW, y - 5);
      ctx.lineTo(-L.halfW, y);
      ctx.lineTo(-gap, y);
      ctx.moveTo(gap, y);
      ctx.lineTo(L.halfW, y);
      ctx.lineTo(L.halfW, y - 5);
    }
    strokeOutlined(ctx, HUD_GREEN, L.baseLw);
    ctx.setLineDash(SOLID_DASH as number[]);

    if (minPitch <= 0 && maxPitch >= 0) {
      const y0 = thetaDeg * L.pxPerDeg;
      ctx.beginPath();
      ctx.moveTo(-L.ladderR * 1.02, y0);
      ctx.lineTo(-22, y0);
      ctx.moveTo(22, y0);
      ctx.lineTo(L.ladderR * 1.02, y0);
      strokeOutlined(ctx, HUD_GREEN, L.compact ? 1.5 : 1.9);
    }

    ctx.font = L.compact ? '700 9.5px ui-monospace, monospace' : '700 10.5px ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = HUD_GREEN;
    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg === 0) continue;
      const y = (thetaDeg - deg) * L.pxPerDeg;
      const lbl = PITCH_LABELS[Math.abs(deg)]!;
      ctx.textAlign = 'right';
      ctx.fillText(lbl, -L.halfW - 4, y);
      ctx.textAlign = 'left';
      ctx.fillText(lbl, L.halfW + 4, y);
    }
    ctx.restore();

    // 速度矢量标记 FPM（与俯仰梯严格 1.0x 共尺）
    const fpmOff = computeFpmScreenOffset(alphaDeg, betaDeg, L.pxPerDeg, L.ladderR);
    const fpmX = L.cx + fpmOff.dx;
    const fpmY = L.cy + fpmOff.dy;
    ctx.beginPath();
    ctx.moveTo(fpmX + 5.5, fpmY);
    ctx.arc(fpmX, fpmY, 5.5, 0, Math.PI * 2);
    ctx.moveTo(fpmX - 14, fpmY);
    ctx.lineTo(fpmX - 5.5, fpmY);
    ctx.moveTo(fpmX + 5.5, fpmY);
    ctx.lineTo(fpmX + 14, fpmY);
    ctx.moveTo(fpmX, fpmY - 5.5);
    ctx.lineTo(fpmX, fpmY - 11);
    strokeOutlined(ctx, HUD_GREEN, L.baseLw);

    // ==================== 2. 顶部航向刻度与保真度徽标 ====================
    const hdgHalf = L.hdgW * 0.5;
    const hdgDeg = psi * RAD2DEG;
    const pxPerHdgDeg = L.hdgW / 50;
    const baseHdg = Math.floor(hdgDeg / 5) * 5;

    ctx.beginPath();
    ctx.moveTo(L.cx - hdgHalf, L.topTapeY);
    ctx.lineTo(L.cx + hdgHalf, L.topTapeY);
    for (let d = baseHdg - 25; d <= baseHdg + 25; d += 5) {
      const x = L.cx + (d - hdgDeg) * pxPerHdgDeg;
      if (x < L.cx - hdgHalf || x > L.cx + hdgHalf) continue;
      const major = ((d % 10) + 10) % 10 === 0;
      ctx.moveTo(x, L.topTapeY);
      ctx.lineTo(x, L.topTapeY - (major ? 7 : 3.5));
    }
    ctx.strokeStyle = HUD_GREEN;
    ctx.lineWidth = L.compact ? 1.15 : 1.35;
    ctx.stroke();

    ctx.font = L.compact ? '700 9.5px ui-monospace, monospace' : '700 10.5px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = HUD_GREEN;
    for (let d = baseHdg - 25; d <= baseHdg + 25; d += 5) {
      const x = L.cx + (d - hdgDeg) * pxPerHdgDeg;
      if (x < L.cx - hdgHalf || x > L.cx + hdgHalf) continue;
      if (((d % 10) + 10) % 10 !== 0) continue;
      const idx = (((d % 360) + 360) % 360) / 10;
      ctx.fillText(HDG_CARDINALS[idx]!, x, L.topTapeY - 10);
    }

    const hdgIdx = ((Math.round(hdgDeg) % 360) + 360) % 360;
    ctx.fillText(HDG_3DIGIT[hdgIdx]!, L.cx, L.topTapeY + 15.5);

    this.drawFidelityBanner(ctx, L.cx, L.topTapeY + 25, fidelity, tableWeight, frame, L.compact);

    // ==================== 3. 左右核心飞行数字 ====================
    ctx.font = L.compact ? '700 12.5px ui-monospace, monospace' : '700 14.5px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(String(Math.round(airspeed)), L.leftX + L.boxW - 21, L.cy + 4);
    ctx.fillText(String(Math.round(altM)), L.rightX + L.boxW - 15, L.cy + 4);

    ctx.font = '700 8.5px ui-monospace, monospace';
    ctx.fillStyle = HUD_GREEN_SOFT;
    ctx.fillText('m/s', L.leftX + L.boxW - 4, L.cy + 4);
    ctx.fillText('m', L.rightX + L.boxW - 4, L.cy + 4);

    const alphaAbs = Math.abs(alphaDeg);
    const alphaColor = alphaAbs > 28 ? HUD_RED : alphaAbs > 18 ? HUD_AMBER : HUD_GREEN;
    const nzAbs = Math.abs(nzG);
    const nzColor = nzAbs > 7.5 ? HUD_RED : nzAbs > 5.5 ? HUD_AMBER : HUD_GREEN;

    const infoFont = L.compact ? '700 10px ui-monospace, monospace' : '700 11.5px ui-monospace, monospace';
    ctx.font = infoFont;
    ctx.textAlign = 'left';

    const leftInfoY = L.cy + 27;
    ctx.fillStyle = HUD_CYAN;
    ctx.fillText(mode.toUpperCase(), L.leftX, L.cy - 22);
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(`M  ${mach.toFixed(2)}`, L.leftX, leftInfoY);
    ctx.fillStyle = alphaColor;
    ctx.fillText(`α  ${alphaDeg.toFixed(1)}°`, L.leftX, leftInfoY + L.lh);
    ctx.fillStyle = nzColor;
    ctx.fillText(`Nz ${nzG.toFixed(1)}G`, L.leftX, leftInfoY + L.lh * 2);

    const lowAltWarn = aglM < 150 && vsiMS < -12;
    const rightInfoY = L.cy + 27;
    ctx.fillStyle = lowAltWarn ? HUD_RED : HUD_GREEN;
    ctx.fillText(`AGL ${Math.round(aglM)}m`, L.rightX, rightInfoY);
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(`VSI ${vsiMS >= 0 ? '+' : ''}${Math.round(vsiMS)}`, L.rightX, rightInfoY + L.lh);
    const gearDn = frame[TF_F_GEAR_DEPLOYED]! > 0.5;
    const wow = Math.round(frame[TF_F_GEAR_CONTACT]!) > 0;
    ctx.fillStyle = wow ? HUD_AMBER : gearDn ? HUD_CYAN : HUD_GREEN_SOFT;
    ctx.fillText(wow ? 'WOW' : gearDn ? 'GEAR DN' : 'GEAR UP', L.rightX, rightInfoY + L.lh * 2);

    // ==================== 4. 战术火控叠加：3D->2D 目标 TD Box + DLZ + 主告警 ====================
    if (tactical) {
      if (tactical.hasTarget) {
        this.drawTacticalTargetAndDlz(ctx, W, H, L, tactical);
      }
      if (tactical.warningLevel !== 'none') {
        this.drawMasterWarning(ctx, L, tactical);
      }
    }

    // ==================== 5. 紧凑底部 TVC + SMS 状态带 ====================
    this.drawBottomAvionicsStrip(
      ctx,
      W,
      H,
      L.compact,
      frame,
      meta,
      throttle,
      abLit,
      thrustKn,
      fuelKg,
      fuelMaxKg
    );

    return true;
  }

  private drawTacticalTargetAndDlz(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    L: HudLayout,
    tactical: TacticalState
  ): void {
    const st = tactical.screenTarget;
    const boxColor = tactical.shootCue ? HUD_AMBER : HUD_GREEN;

    if (st.active) {
      const tx = st.screenXNorm * W;
      const ty = st.screenYNorm * H;
      const rngKm = (tactical.targetRangeM / 1000).toFixed(1);

      if (st.onScreen) {
        const s = L.compact ? 9 : 11;
        ctx.beginPath();
        ctx.rect(tx - s, ty - s, s * 2, s * 2);
        if (tactical.shootCue) {
          ctx.moveTo(tx, ty - s - 5);
          ctx.lineTo(tx + s + 5, ty);
          ctx.lineTo(tx, ty + s + 5);
          ctx.lineTo(tx - s - 5, ty);
          ctx.closePath();
        }
        strokeOutlined(ctx, boxColor, 1.4);

        ctx.font = L.compact ? '700 9px ui-monospace, monospace' : '700 10px ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.fillStyle = boxColor;
        ctx.fillText(`${rngKm}km`, tx + s + 5, ty - 2);
        ctx.fillStyle = HUD_GREEN_SOFT;
        const vcSign = tactical.closureRateMS >= 0 ? '+' : '';
        ctx.fillText(`Vc ${vcSign}${Math.round(tactical.closureRateMS)}`, tx + s + 5, ty + 9);
      } else {
        const r = Math.min(L.ladderR * 1.25, Math.min(W, H) * 0.36);
        const ax = L.cx + Math.cos(st.edgeAngleRad) * r;
        const ay = L.cy + Math.sin(st.edgeAngleRad) * r;
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(st.edgeAngleRad);
        ctx.beginPath();
        ctx.moveTo(8, 0);
        ctx.lineTo(-4, -5);
        ctx.lineTo(-2, 0);
        ctx.lineTo(-4, 5);
        ctx.closePath();
        ctx.fillStyle = HUD_AMBER;
        ctx.fill();
        ctx.restore();
      }
    }

    if (tactical.remainingVehicles > 0) {
      const dlzX = L.rightX + L.boxW + (L.compact ? 10 : 14);
      if (dlzX + 14 < W) {
        const dlzH = L.compact ? 74 : 96;
        const dlzTop = L.cy - dlzH * 0.5;
        const rSpan = Math.max(100, tactical.rMaxM - tactical.rMinM);
        const rNeFrac = Math.max(0.1, Math.min(0.9, (tactical.rNeM - tactical.rMinM) / rSpan));
        const rNeY = dlzTop + (1 - rNeFrac) * dlzH;

        ctx.strokeStyle = HUD_GREEN_SOFT;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(dlzX, dlzTop);
        ctx.lineTo(dlzX + 7, dlzTop);
        ctx.moveTo(dlzX, dlzTop);
        ctx.lineTo(dlzX, dlzTop + dlzH);
        ctx.moveTo(dlzX, dlzTop + dlzH);
        ctx.lineTo(dlzX + 7, dlzTop + dlzH);
        ctx.stroke();

        ctx.fillStyle = tactical.inNoEscapeZone ? 'rgba(245, 166, 35, 0.55)' : 'rgba(50, 255, 128, 0.28)';
        ctx.fillRect(dlzX + 1, rNeY, 5, dlzTop + dlzH - rNeY);

        const caretY = dlzTop + (1 - tactical.dlzRatio) * dlzH;
        ctx.fillStyle = tactical.shootCue ? HUD_AMBER : HUD_GREEN;
        ctx.beginPath();
        ctx.moveTo(dlzX - 1, caretY);
        ctx.lineTo(dlzX - 7, caretY - 3.5);
        ctx.lineTo(dlzX - 7, caretY + 3.5);
        ctx.closePath();
        ctx.fill();

        if (tactical.shootCue) {
          ctx.font = '700 9.5px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.fillStyle = HUD_AMBER;
          ctx.fillText('SHOOT', L.cx, L.cy + L.ladderR * 0.88);
        }
      }
    }
  }

  private drawMasterWarning(
    ctx: CanvasRenderingContext2D,
    L: HudLayout,
    tactical: TacticalState
  ): void {
    const isCrit = tactical.warningLevel === 'warning';
    const col = isCrit ? HUD_RED : HUD_AMBER;
    const wy = L.cy - L.ladderR * 0.72;
    const bw = L.compact ? 92 : 112;
    const bh = L.compact ? 20 : 24;

    ctx.fillStyle = isCrit ? 'rgba(68, 12, 14, 0.88)' : 'rgba(56, 36, 8, 0.86)';
    ctx.fillRect(L.cx - bw * 0.5, wy - bh * 0.5, bw, bh);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(L.cx - bw * 0.5, wy - bh * 0.5, bw, bh);

    ctx.font = L.compact ? '700 10.5px ui-monospace, monospace' : '700 12px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isCrit ? '#ffe4e6' : '#fef3c7';
    ctx.fillText(tactical.warningText, L.cx, wy + 0.5);
    ctx.textBaseline = 'alphabetic';
  }

  private drawFidelityBanner(
    ctx: CanvasRenderingContext2D,
    cx: number,
    y: number,
    fidelity: FidelityTag,
    tableWeight: number,
    frame: Float64Array,
    compact: boolean
  ): void {
    const style = getFidelityBadgeStyle(fidelity);
    const isWarn = fidelity === 'synthetic_extension' || fidelity === 'illustrative';
    const text = compact
      ? `${style.labelZh} w=${tableWeight.toFixed(2)}`
      : `${style.labelZh} / ${style.labelEn}  w=${tableWeight.toFixed(2)}`;

    ctx.font = compact
      ? '700 9px ui-monospace, monospace'
      : '700 10px ui-monospace, monospace';
    const bannerKey = `${fidelity}|${compact ? 1 : 0}`;
    if (bannerKey !== this.cachedBannerKey) {
      this.cachedBannerKey = bannerKey;
      const sample = compact
        ? `${style.labelZh} w=1.00`
        : `${style.labelZh} / ${style.labelEn}  w=1.00`;
      this.cachedBannerWidth = ctx.measureText(sample).width;
    }
    const padX = isWarn ? 10 : 8;
    const boxH = compact ? 16 : 19;
    const boxW = this.cachedBannerWidth + padX * 2 + 3;
    const left = cx - boxW * 0.5;

    ctx.fillStyle = style.bg;
    ctx.fillRect(left, y, boxW, boxH);
    ctx.strokeStyle = style.border;
    ctx.lineWidth = isWarn ? 1.4 : 1;
    ctx.strokeRect(left, y, boxW, boxH);
    ctx.fillStyle = style.border;
    ctx.fillRect(left, y, 2.5, boxH);

    ctx.fillStyle = style.text;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, cx + 1, y + boxH * 0.5 + 0.5);

    const slowMo = frame[TF_PROTECTIVE_SLOWMO]! > 0.5;
    const customFcs = frame[TF_CUSTOM_FCS_ACTIVE]! > 0.5;
    if (slowMo || customFcs) {
      const slowPct = slowMo ? Math.round(frame[TF_SIM_SPEED_RATIO]! * 100) : 0;
      const subText =
        customFcs && slowMo
          ? `CUSTOM FCS · 慢放 ${slowPct}%`
          : customFcs
            ? 'CUSTOM FCS'
            : `保护性慢放 ${slowPct}%`;
      const subY = y + boxH + 3;
      ctx.font = '700 9px ui-monospace, monospace';
      const subKey = `${customFcs ? 1 : 0}|${slowMo ? 1 : 0}`;
      if (subKey !== this.cachedSubKey) {
        this.cachedSubKey = subKey;
        this.cachedSubWidth = ctx.measureText(subText).width + 14;
      }
      const sw = this.cachedSubWidth;
      ctx.fillStyle = slowMo ? 'rgba(64, 16, 16, 0.88)' : 'rgba(8, 30, 42, 0.86)';
      ctx.fillRect(cx - sw * 0.5, subY, sw, 15);
      ctx.strokeStyle = slowMo ? HUD_RED : HUD_CYAN;
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - sw * 0.5, subY, sw, 15);
      ctx.fillStyle = slowMo ? '#fee2e2' : '#dcf7ff';
      ctx.fillText(subText, cx, subY + 8);
    }
    ctx.textBaseline = 'alphabetic';
  }

  private drawBottomAvionicsStrip(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    compact: boolean,
    frame: Float64Array,
    meta: ScenarioRuntimeMeta | null,
    throttle: number,
    abLit: boolean,
    thrustKn: number,
    fuelKg: number,
    fuelMaxKg: number
  ): void {
    const nCount = Math.round(frame[TF_F_NOZZLE_COUNT]!);
    const tvc = computeTvcIndicatorState(
      meta?.airframeKind,
      nCount,
      frame[TF_F_NOZZLE_0]! * RAD2DEG,
      frame[TF_F_NOZZLE_1]! * RAD2DEG,
      frame[TF_F_NOZZLE_2]! * RAD2DEG,
      frame[TF_F_NOZZLE_3]! * RAD2DEG
    );

    const tvcW = compact ? 162 : 196;
    const storesW = compact ? 148 : 176;
    const h = compact ? 42 : 52;
    const botY = H - (this.touchControlsActive ? (compact ? 94 : 112) : compact ? 58 : 66);

    if (this.touchControlsActive) {
      const totalNeed = tvcW + storesW + 10;
      const joySafe = compact ? 132 : 162;
      if (W - joySafe * 2 < totalNeed) {
        const miniW = Math.min(184, W - 24);
        const mx = (W - miniW) * 0.5;
        this.drawTvcBox(ctx, mx, botY, miniW, 38, tvc, throttle, abLit, thrustKn, fuelKg, fuelMaxKg, true);
        return;
      }
      const startX = (W - totalNeed) * 0.5;
      this.drawTvcBox(ctx, startX, botY, tvcW, h, tvc, throttle, abLit, thrustKn, fuelKg, fuelMaxKg, compact);
      this.drawStoresBox(ctx, startX + tvcW + 10, botY, storesW, h, frame, meta, compact);
      return;
    }

    const padX = compact ? 14 : 22;
    this.drawTvcBox(ctx, padX, botY, tvcW, h, tvc, throttle, abLit, thrustKn, fuelKg, fuelMaxKg, compact);
    this.drawStoresBox(ctx, W - padX - storesW, botY, storesW, h, frame, meta, compact);
  }

  private drawTvcBox(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    tvc: TvcIndicatorState,
    throttle: number,
    abLit: boolean,
    thrustKn: number,
    fuelKg: number,
    fuelMaxKg: number,
    compact: boolean
  ): void {
    ctx.fillStyle = HUD_PANEL_BG;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = 'rgba(50, 255, 128, 0.38)';
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, w, h);

    const r = compact ? 13 : 16;
    const rcx = x + r + 8;
    const rcy = y + h * 0.5;
    ctx.strokeStyle = 'rgba(50, 255, 128, 0.42)';
    ctx.beginPath();
    ctx.arc(rcx, rcy, r, 0, Math.PI * 2);
    ctx.moveTo(rcx - r, rcy);
    ctx.lineTo(rcx + r, rcy);
    ctx.moveTo(rcx, rcy - r);
    ctx.lineTo(rcx, rcy + r);
    ctx.stroke();

    ctx.fillStyle = HUD_CYAN;
    ctx.beginPath();
    ctx.arc(rcx + tvc.dotX * (r - 2.5), rcy + tvc.dotY * (r - 2.5), 3, 0, Math.PI * 2);
    ctx.fill();

    const tx = rcx + r + 8;
    ctx.font = compact ? '700 9px ui-monospace, monospace' : '700 10px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(tvc.label, tx, y + (compact ? 12 : 15));
    ctx.fillStyle = abLit ? HUD_AMBER : '#b8f7cf';
    ctx.fillText(
      `PLA ${(throttle * 100).toFixed(0)}% ${abLit ? 'A/B' : 'MIL'} ${thrustKn.toFixed(0)}kN`,
      tx,
      y + (compact ? 24 : 29)
    );

    const fuelFrac = Math.max(0, Math.min(1, fuelKg / fuelMaxKg));
    const barW = Math.max(20, w - (tx - x) - 8);
    const barY = y + h - (compact ? 9 : 11);
    ctx.fillStyle = 'rgba(24, 36, 46, 0.9)';
    ctx.fillRect(tx, barY, barW, 4);
    ctx.fillStyle = fuelFrac < 0.2 ? HUD_RED : HUD_GREEN;
    ctx.fillRect(tx, barY, barW * fuelFrac, 4);
  }

  private drawStoresBox(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    frame: Float64Array,
    meta: ScenarioRuntimeMeta | null,
    compact: boolean
  ): void {
    const vCount = Math.round(frame[TF_VEHICLE_COUNT]!);
    const storesMask = Math.round(frame[TF_F_STORES_MASK]!);

    ctx.fillStyle = HUD_PANEL_BG;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = 'rgba(50, 255, 128, 0.38)';
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, w, h);

    ctx.font = compact ? '700 9px ui-monospace, monospace' : '700 10px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(`SMS (${vCount})`, x + 7, y + (compact ? 12 : 15));

    if (vCount === 0) {
      ctx.font = '600 9px ui-monospace, monospace';
      ctx.fillStyle = '#8ea1b2';
      ctx.fillText('CLEAN CONFIG', x + 7, y + (compact ? 28 : 33));
      return;
    }

    ctx.font = compact ? '600 8.5px ui-monospace, monospace' : '600 9.5px ui-monospace, monospace';
    const rowStep = compact ? 13 : 16;
    for (let i = 0; i < Math.min(vCount, 2); i++) {
      const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
      const flags = Math.round(frame[base + V_OFF_FLAGS]!);
      const mounted = (flags & V_FLAG_MOUNTED) !== 0;
      const onRail = (flags & V_FLAG_ON_RAIL) !== 0;
      const burning = (flags & V_FLAG_BURNING) !== 0;
      const guid = (flags & V_FLAG_GUIDANCE) !== 0;
      const cpa = (flags & V_FLAG_CPA_REACHED) !== 0;
      const mach = frame[base + V_OFF_MACH]!;
      const rng = frame[base + V_OFF_RANGE]!;
      const bestCpa = frame[base + V_OFF_BEST_CPA]!;
      const label = meta?.vehicleIds[i] ?? `V${i + 1}`;
      const rowY = y + (compact ? 24 : 30) + i * rowStep;

      if (mounted) {
        const attachedBit = (storesMask & (1 << i)) !== 0;
        ctx.fillStyle = attachedBit ? '#c6fce0' : '#8ea1b2';
        ctx.fillText(`${label}: RDY`, x + 7, rowY);
      } else if (cpa) {
        ctx.fillStyle = HUD_GREEN;
        ctx.fillText(`${label}: CPA ${bestCpa >= 0 ? bestCpa.toFixed(1) : '--'}m`, x + 7, rowY);
      } else {
        ctx.fillStyle = burning ? HUD_AMBER : HUD_CYAN;
        const st = onRail ? 'RAIL' : burning ? 'BURN' : guid ? 'GLIDE' : 'FREE';
        const rngStr = rng >= 0 ? `${(rng / 1000).toFixed(1)}km` : '--';
        ctx.fillText(`${label}: ${st} M${mach.toFixed(1)} ${rngStr}`, x + 7, rowY);
      }
    }
  }
}
