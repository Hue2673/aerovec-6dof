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

/**
 * 强约束 2D HUD 上下文参数：
 * 严禁加入 desynchronized: true，否则 Android Chromium/Edge 硬件叠层丢失 Alpha 通道，
 * 将清屏像素渲染为纯黑遮死底层 3D 视景。
 */
export const HUD_CONTEXT_ATTRIBUTES: Readonly<CanvasRenderingContext2DSettings> = Object.freeze({
  alpha: true
});

// 预分配常量标签查找表（彻底消除热循环临时字符串分配）
const PITCH_LABELS: readonly string[] = Array.from({ length: 91 }, (_, i) => String(i));
const HDG_CARDINALS: readonly string[] = Array.from({ length: 36 }, (_, i) =>
  i === 0 ? 'N' : i === 9 ? 'E' : i === 18 ? 'S' : i === 27 ? 'W' : i < 10 ? `0${i}` : `${i}`
);
const HDG_3DIGIT: readonly string[] = Array.from({ length: 360 }, (_, i) =>
  String(i).padStart(3, '0')
);
// 空速动态滚动标尺标签：0 ~ 1500 m/s，步长 50 m/s
const SPD_TAPE_LABELS: readonly string[] = Array.from({ length: 31 }, (_, i) => String(i * 50));
// 高度动态滚动标尺标签：0 ~ 30000 m，步长 500 m（以 km 简化显示，如 0.5 / 1.0 / 3.0）
const ALT_TAPE_LABELS: readonly string[] = Array.from({ length: 61 }, (_, i) => {
  const m = i * 500;
  return m < 1000 ? String(m) : `${(m / 1000).toFixed(1)}k`;
});

const HUD_GREEN = '#36ff88';
const HUD_GREEN_SOFT = 'rgba(54, 255, 136, 0.56)';
const HUD_GREEN_TICK = 'rgba(54, 255, 136, 0.78)';
const HUD_OUTLINE = 'rgba(2, 12, 7, 0.68)';
const HUD_BACKDROP = 'rgba(4, 10, 14, 0.40)';
const HUD_PANEL_BG = 'rgba(5, 11, 16, 0.72)';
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
 * 纯函数计算 HUD 自适应合成策略（视网膜锐度优先）：
 * - 流畅帧率（<= 21ms，即 >= 48 FPS）下严格 0ms 间隔与 1.0x 原生视网膜像素倍率，绝不糊字；
 * - 仅在真实帧率持续掉出 48 FPS 以下时才温和错峰，且最低像素倍率不低于 0.78，确保刻度始终清晰可读。
 */
export function computeHudAdaptivePolicy(frameIntervalEmaMs: number): HudAdaptivePolicy {
  if (!Number.isFinite(frameIntervalEmaMs) || frameIntervalEmaMs <= 21) {
    return { minIntervalMs: 0, pixelScale: 1.0 };
  }
  if (frameIntervalEmaMs <= 38) {
    return { minIntervalMs: 24, pixelScale: 0.92 };
  }
  if (frameIntervalEmaMs <= 75) {
    return { minIntervalMs: 55, pixelScale: 0.84 };
  }
  return { minIntervalMs: 90, pixelScale: 0.78 };
}

/**
 * 高过载（|Nz| > 5.5G）屏幕边缘压暗系数纯计算（0 = 无压暗，最高 0.56；常温 1G 零开销）
 */
export function computeGlocVignetteAlpha(nzG: number): number {
  const excess = Math.abs(nzG) - 5.5;
  if (!Number.isFinite(excess) || excess <= 0) return 0;
  return Math.min(0.56, (excess / 3.8) * 0.56);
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

/** 正交细线与边框半像素对齐：在视网膜高 DPR 下使衍射绿线刀削般锐利，无虚边重影 */
function snapHalf(v: number): number {
  return Math.round(v) + 0.5;
}

function strokeOutlined(ctx: CanvasRenderingContext2D, color: string, lineWidth: number): void {
  ctx.strokeStyle = HUD_OUTLINE;
  ctx.lineWidth = lineWidth + 1.4;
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
  fontMainNum: string;
  fontUnit: string;
  fontInfo: string;
  fontSmall: string;
  fontTiny: string;
}

/**
 * 极简高性能 DCS 衍射平显 HUD（Canvas 2D）：
 * - 严格使用 getContext('2d', { alpha: true })（严禁 desynchronized: true，防止 Android 透明区黑屏）；
 * - 左右动态滚动空速/高度刻度尺 + 尖角指针卡口读数框 + 1:1 共尺俯仰梯与 FPM；
 * - 高过载（|Nz| > 5.5G）柔和边缘压暗 + 字体状态缓存 + 零 GC 查找表，1x 单帧 < 2.0ms。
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
  private slowPolicyStreak = 0;
  private dirty = true;

  private cachedBannerKey = '';
  private cachedBannerWidth = 156;
  private cachedSubKey = '';
  private cachedSubWidth = 110;
  private curFont = '';
  // 热路径数字文本缓存（数值未变时零字符串拼接）
  private cachedSpdInt = -999999;
  private cachedSpdStr = '0';
  private cachedAltInt = -999999;
  private cachedAltStr = '0';
  private cachedMachKey = -1;
  private cachedMachStr = 'M  0.00';
  private cachedAlphaKey = -99999;
  private cachedAlphaStr = 'α  0.0°';
  private cachedNzKey = -99999;
  private cachedNzStr = 'Nz 1.0G';
  private cachedAglInt = -999999;
  private cachedAglStr = 'AGL 0m';
  private cachedVsiInt = -999999;
  private cachedVsiStr = 'VSI +0';
  private cachedPlaKey = '';
  private cachedPlaStr = '';
  private cachedFidelityTextKey = '';
  private cachedFidelityText = '';
  private cachedRngKey = -1;
  private cachedRngStr = '';
  private cachedVcKey = -99999;
  private cachedVcStr = '';
  private layout: HudLayout;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    // 严禁 desynchronized: true：Android Chromium/Edge 硬件叠层下会丢失 Alpha 通道导致清屏区域全黑
    const context = canvas.getContext('2d', HUD_CONTEXT_ATTRIBUTES);
    if (!context) {
      throw new Error('Failed to initialize 2D context for HudCanvas');
    }
    this.ctx = context;
    this.layout = this.computeLayout(1280, 720);
    this.resize(canvas.clientWidth || 1280, canvas.clientHeight || 720);
  }

  private setFont(font: string): void {
    if (this.curFont !== font) {
      this.curFont = font;
      this.ctx.font = font;
    }
  }

  private computeLayout(W: number, H: number): HudLayout {
    const compact = H < 460 || W < 820;
    const cx = W * 0.5;
    const cy = H * 0.5;
    const ladderR = Math.min(W * 0.2, H * (compact ? 0.265 : 0.28));
    const pxPerDeg = ladderR / 18;
    const halfW = compact ? 38 : 54;
    const topTapeY = compact ? 50 : 62;
    const hdgW = compact ? 184 : 246;
    const boxW = compact ? 66 : 80;
    const tapeH = compact ? 114 : 180;
    const leftX = compact ? Math.max(12, cx - ladderR - 96) : Math.max(24, cx - ladderR - 144);
    const rightX = compact
      ? Math.min(W - boxW - 16, cx + ladderR + 30)
      : Math.min(W - boxW - 28, cx + ladderR + 62);
    const lh = compact ? 13.5 : 16.5;
    const baseLw = compact ? 1.2 : 1.5;
    return {
      compact,
      cx,
      cy,
      ladderR,
      pxPerDeg,
      halfW,
      topTapeY,
      hdgW,
      leftX,
      rightX,
      boxW,
      tapeH,
      lh,
      baseLw,
      fontMainNum: compact ? '700 12px ui-monospace, monospace' : '700 14px ui-monospace, monospace',
      fontUnit: '700 8px ui-monospace, monospace',
      fontInfo: compact ? '700 9.5px ui-monospace, monospace' : '700 11px ui-monospace, monospace',
      fontSmall: compact ? '700 9px ui-monospace, monospace' : '700 10px ui-monospace, monospace',
      fontTiny: compact ? '600 8.5px ui-monospace, monospace' : '600 9.5px ui-monospace, monospace'
    };
  }

  public updateAdaptivePolicy(frameIntervalEmaMs: number, nowMs: number): void {
    if (nowMs - this.lastPolicyAdjustMs < 900) return;
    if (frameIntervalEmaMs > 21) {
      this.slowPolicyStreak++;
      if (this.slowPolicyStreak < 3) {
        this.lastPolicyAdjustMs = nowMs;
        return;
      }
    } else {
      this.slowPolicyStreak = 0;
    }
    const next = computeHudAdaptivePolicy(frameIntervalEmaMs);
    this.minIntervalMs = next.minIntervalMs;
    if (Math.abs(next.pixelScale - this.pixelScale) >= 0.06) {
      this.lastPolicyAdjustMs = nowMs;
      this.pixelScale = next.pixelScale;
      this.applyCanvasBufferSize();
    }
  }

  private applyCanvasBufferSize(): void {
    const nextDpr = Math.max(0.78, Number((this.baseDpr * this.pixelScale).toFixed(2)));
    if (Math.abs(nextDpr - this.effectiveDpr) >= 0.05 || this.canvas.width === 0) {
      this.effectiveDpr = nextDpr;
      this.canvas.width = Math.max(1, Math.round(this.width * this.effectiveDpr));
      this.canvas.height = Math.max(1, Math.round(this.height * this.effectiveDpr));
      this.curFont = '';
      this.dirty = true;
    }
  }

  public markDirty(): void {
    this.dirty = true;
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
    // 解除移动端 1.0x 死锁：移动与桌面均对齐原生视网膜 DPR（最高 2.5x），与 DOM 顶栏字体处于同一锐度梯队
    this.baseDpr = Math.min(window.devicePixelRatio || 1, 2.5);
    this.width = cssWidth;
    this.height = cssHeight;
    this.effectiveDpr = Math.max(0.78, Number((this.baseDpr * this.pixelScale).toFixed(2)));
    this.canvas.width = Math.max(1, Math.round(cssWidth * this.effectiveDpr));
    this.canvas.height = Math.max(1, Math.round(cssHeight * this.effectiveDpr));
    this.layout = this.computeLayout(cssWidth, cssHeight);
    this.cachedBannerKey = '';
    this.cachedSubKey = '';
    this.curFont = '';
    this.dirty = true;
  }

  /**
   * 绘制高过载柔和边缘压暗（仅 |Nz| > 5.5G 时触发，常态 1G 零开销）
   */
  private drawGlocVignette(ctx: CanvasRenderingContext2D, W: number, H: number, nzG: number): void {
    const alpha = computeGlocVignetteAlpha(nzG);
    if (alpha <= 0.01) return;
    const isNeg = nzG < 0;
    const rgb = isNeg ? '110, 14, 16' : '2, 5, 9';
    const rInner = Math.min(W, H) * 0.34;
    const rOuter = Math.max(W, H) * 0.64;
    const grad = ctx.createRadialGradient(W * 0.5, H * 0.5, rInner, W * 0.5, H * 0.5, rOuter);
    grad.addColorStop(0, `rgba(${rgb}, 0)`);
    grad.addColorStop(0.65, `rgba(${rgb}, ${(alpha * 0.45).toFixed(3)})`);
    grad.addColorStop(1, `rgba(${rgb}, ${alpha.toFixed(3)})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);
  }

  /**
   * 绘制左右动态滚动空速/高度刻度尺 + 尖角指针读数卡口（DCS F-16/F/A-18 光学平显布局）
   */
  private drawScrollingTapesAndChrome(
    ctx: CanvasRenderingContext2D,
    L: HudLayout,
    airspeed: number,
    altM: number
  ): void {
    const hdgHalf = L.hdgW * 0.5;
    const lBarX = L.leftX + L.boxW + 7;
    const rBarX = L.rightX - 7;
    const tapeTop = L.cy - L.tapeH * 0.5;
    const tapeBot = L.cy + L.tapeH * 0.5;

    // 1. 批量绘制暗透底条（1 次 fillStyle）
    ctx.fillStyle = HUD_BACKDROP;
    ctx.fillRect(L.cx - hdgHalf - 4, L.topTapeY - 21, L.hdgW + 8, 22);
    ctx.fillRect(L.leftX - 3, L.cy - 34, L.boxW + 6, 16);
    ctx.fillRect(L.leftX - 3, L.cy + 18, L.boxW + 8, L.lh * 3 + 5);
    ctx.fillRect(L.rightX - 3, L.cy + 18, L.boxW + 8, L.lh * 3 + 5);

    // 2. 动态滚动空速（左）与高度（右）刻度尺
    const spdPxPerUnit = L.tapeH / 160; // 可视窗口 160 m/s
    const minSpdTick = Math.max(0, Math.floor((airspeed - 90) / 10) * 10);
    const maxSpdTick = Math.min(1500, Math.ceil((airspeed + 90) / 10) * 10);

    const altPxPerUnit = L.tapeH / 1400; // 可视窗口 1400 m
    const minAltTick = Math.max(0, Math.floor((altM - 800) / 100) * 100);
    const maxAltTick = Math.min(30000, Math.ceil((altM + 800) / 100) * 100);

    // 合并左右竖脊与全部动态刻度线为 1 次 stroke（半像素对齐保证线条刀削般锐利）
    const lBarSnap = snapHalf(lBarX);
    const rBarSnap = snapHalf(rBarX);
    ctx.beginPath();
    ctx.moveTo(lBarSnap, Math.round(tapeTop));
    ctx.lineTo(lBarSnap, Math.round(tapeBot));
    ctx.moveTo(rBarSnap, Math.round(tapeTop));
    ctx.lineTo(rBarSnap, Math.round(tapeBot));
    for (let s = minSpdTick; s <= maxSpdTick; s += 10) {
      const y = L.cy - (s - airspeed) * spdPxPerUnit;
      if (y < tapeTop || y > tapeBot) continue;
      const major = s % 50 === 0;
      const sy = snapHalf(y);
      ctx.moveTo(lBarSnap, sy);
      ctx.lineTo(lBarSnap - (major ? 7 : 3.5), sy);
    }
    for (let a = minAltTick; a <= maxAltTick; a += 100) {
      const y = L.cy - (a - altM) * altPxPerUnit;
      if (y < tapeTop || y > tapeBot) continue;
      const major = a % 500 === 0;
      const sy = snapHalf(y);
      ctx.moveTo(rBarSnap, sy);
      ctx.lineTo(rBarSnap + (major ? 7 : 3.5), sy);
    }
    ctx.strokeStyle = HUD_GREEN_TICK;
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // 滚动刻度数字（避开中央读数框及右侧 AGL/VSI/GEAR 信息区，零重叠）
    const infoZoneBot = L.cy + 22 + L.lh * 3;
    this.setFont(L.fontTiny);
    ctx.fillStyle = HUD_GREEN_SOFT;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (let s = minSpdTick; s <= maxSpdTick; s += 10) {
      if (s % 50 !== 0) continue;
      const y = L.cy - (s - airspeed) * spdPxPerUnit;
      if (y < tapeTop + 5 || y > tapeBot - 5 || Math.abs(y - L.cy) < 18) continue;
      const lbl = SPD_TAPE_LABELS[s / 50];
      if (lbl) ctx.fillText(lbl, lBarX - 9, y);
    }
    ctx.textAlign = 'left';
    for (let a = minAltTick; a <= maxAltTick; a += 100) {
      if (a % 500 !== 0) continue;
      const y = L.cy - (a - altM) * altPxPerUnit;
      if (y < tapeTop + 5 || y > tapeBot - 5 || (y > L.cy - 18 && y < infoZoneBot)) continue;
      const lbl = ALT_TAPE_LABELS[a / 500];
      if (lbl) ctx.fillText(lbl, rBarX + 9, y);
    }
    ctx.textBaseline = 'alphabetic';

    // 3. 尖角指针卡口读数框（覆盖刻度中央） + 航向读数框 + 固定机头水线 (-W-)
    const boxHalfH = 14;
    ctx.fillStyle = HUD_PANEL_BG;
    // 航向框
    ctx.fillRect(L.cx - 22, L.topTapeY + 4, 44, 17);
    // 左空速尖角框
    ctx.beginPath();
    ctx.moveTo(L.leftX, L.cy - boxHalfH);
    ctx.lineTo(L.leftX + L.boxW, L.cy - boxHalfH);
    ctx.lineTo(lBarX - 1, L.cy);
    ctx.lineTo(L.leftX + L.boxW, L.cy + boxHalfH);
    ctx.lineTo(L.leftX, L.cy + boxHalfH);
    ctx.closePath();
    ctx.fill();
    // 右高度尖角框
    ctx.beginPath();
    ctx.moveTo(L.rightX + L.boxW, L.cy - boxHalfH);
    ctx.lineTo(L.rightX, L.cy - boxHalfH);
    ctx.lineTo(rBarX + 1, L.cy);
    ctx.lineTo(L.rightX, L.cy + boxHalfH);
    ctx.lineTo(L.rightX + L.boxW, L.cy + boxHalfH);
    ctx.closePath();
    ctx.fill();

    // 单批描边：航向框 + 航向三角游标 + 左右尖角读数框 + 中央机头水线 (-W-)（正交边框半像素对齐）
    const hdgBoxX = snapHalf(L.cx - 22);
    const hdgBoxY = snapHalf(L.topTapeY + 4);
    const lxS = snapHalf(L.leftX);
    const lxEndS = snapHalf(L.leftX + L.boxW);
    const rxS = snapHalf(L.rightX);
    const rxEndS = snapHalf(L.rightX + L.boxW);
    const cyTopS = snapHalf(L.cy - boxHalfH);
    const cyBotS = snapHalf(L.cy + boxHalfH);
    const cyS = snapHalf(L.cy);
    ctx.beginPath();
    ctx.rect(hdgBoxX, hdgBoxY, 44, 17);
    ctx.moveTo(L.cx, L.topTapeY + 1);
    ctx.lineTo(L.cx - 3.5, L.topTapeY + 4);
    ctx.lineTo(L.cx + 3.5, L.topTapeY + 4);
    ctx.closePath();
    // 左框
    ctx.moveTo(lxS, cyTopS);
    ctx.lineTo(lxEndS, cyTopS);
    ctx.lineTo(lBarX - 1, cyS);
    ctx.lineTo(lxEndS, cyBotS);
    ctx.lineTo(lxS, cyBotS);
    ctx.closePath();
    // 右框
    ctx.moveTo(rxEndS, cyTopS);
    ctx.lineTo(rxS, cyTopS);
    ctx.lineTo(rBarX + 1, cyS);
    ctx.lineTo(rxS, cyBotS);
    ctx.lineTo(rxEndS, cyBotS);
    ctx.closePath();
    // 机头水线 (-W-)
    ctx.moveTo(L.cx - 17, cyS);
    ctx.lineTo(L.cx - 6.5, cyS);
    ctx.lineTo(L.cx - 3.2, cyS + 4.5);
    ctx.lineTo(L.cx, cyS);
    ctx.lineTo(L.cx + 3.2, cyS + 4.5);
    ctx.lineTo(L.cx + 6.5, cyS);
    ctx.lineTo(L.cx + 17, cyS);
    ctx.strokeStyle = HUD_GREEN;
    ctx.lineWidth = L.baseLw;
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

    // 高过载（>5.5G）柔和边缘压暗（常态 1G 零开销）
    this.drawGlocVignette(ctx, W, H, nzG);

    // 左右动态滚动刻度尺 + 读数卡口 + 中央机头水线
    this.drawScrollingTapesAndChrome(ctx, L, airspeed, altM);

    // ==================== 1. 中央衍射俯仰梯 ====================
    const thetaDeg = theta * RAD2DEG;
    const minPitch = Math.max(-90, Math.floor((thetaDeg - 22) / 5) * 5);
    const maxPitch = Math.min(90, Math.ceil((thetaDeg + 22) / 5) * 5);
    const gap = 20;

    ctx.save();
    ctx.beginPath();
    ctx.rect(L.cx - L.ladderR * 1.15, L.cy - L.ladderR * 0.9, L.ladderR * 2.3, L.ladderR * 1.8);
    ctx.clip();
    ctx.translate(L.cx, L.cy);
    ctx.rotate(-phi);

    ctx.beginPath();
    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg <= 0) continue;
      const y = (thetaDeg - deg) * L.pxPerDeg;
      const w = deg % 10 === 0 ? L.halfW : L.halfW * 0.72;
      ctx.moveTo(-w, y + 4.5);
      ctx.lineTo(-w, y);
      ctx.lineTo(-gap, y);
      ctx.moveTo(gap, y);
      ctx.lineTo(w, y);
      ctx.lineTo(w, y + 4.5);
    }
    ctx.strokeStyle = HUD_GREEN;
    ctx.lineWidth = L.baseLw;
    ctx.stroke();

    ctx.setLineDash(NEG_PITCH_DASH as number[]);
    ctx.beginPath();
    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg >= 0) continue;
      const y = (thetaDeg - deg) * L.pxPerDeg;
      const w = deg % 10 === 0 ? L.halfW : L.halfW * 0.72;
      ctx.moveTo(-w, y - 4.5);
      ctx.lineTo(-w, y);
      ctx.lineTo(-gap, y);
      ctx.moveTo(gap, y);
      ctx.lineTo(w, y);
      ctx.lineTo(w, y - 4.5);
    }
    ctx.strokeStyle = HUD_GREEN;
    ctx.lineWidth = L.baseLw;
    ctx.stroke();
    ctx.setLineDash(SOLID_DASH as number[]);

    if (minPitch <= 0 && maxPitch >= 0) {
      const y0 = thetaDeg * L.pxPerDeg;
      ctx.beginPath();
      ctx.moveTo(-L.ladderR * 1.02, y0);
      ctx.lineTo(-22, y0);
      ctx.moveTo(22, y0);
      ctx.lineTo(L.ladderR * 1.02, y0);
      strokeOutlined(ctx, HUD_GREEN, L.compact ? 1.45 : 1.8);
    }

    // DCS 规范：每 10° 标注俯仰角数字（5° 短杠不标字），更清爽且削减一半 fillText 开销
    this.setFont(L.fontSmall);
    ctx.textBaseline = 'middle';
    ctx.fillStyle = HUD_GREEN;
    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg === 0 || deg % 10 !== 0) continue;
      const y = (thetaDeg - deg) * L.pxPerDeg;
      const lbl = PITCH_LABELS[Math.abs(deg)]!;
      ctx.textAlign = 'right';
      ctx.fillText(lbl, -L.halfW - 4, y);
      ctx.textAlign = 'left';
      ctx.fillText(lbl, L.halfW + 4, y);
    }
    ctx.restore();
    this.curFont = '';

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

    const topY = snapHalf(L.topTapeY);
    ctx.beginPath();
    ctx.moveTo(Math.round(L.cx - hdgHalf), topY);
    ctx.lineTo(Math.round(L.cx + hdgHalf), topY);
    for (let d = baseHdg - 25; d <= baseHdg + 25; d += 5) {
      const x = L.cx + (d - hdgDeg) * pxPerHdgDeg;
      if (x < L.cx - hdgHalf || x > L.cx + hdgHalf) continue;
      const major = ((d % 10) + 10) % 10 === 0;
      const sx = snapHalf(x);
      ctx.moveTo(sx, topY);
      ctx.lineTo(sx, topY - (major ? 7 : 3.5));
    }
    ctx.strokeStyle = HUD_GREEN;
    ctx.lineWidth = L.compact ? 1.15 : 1.3;
    ctx.stroke();

    this.setFont(L.fontSmall);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = HUD_GREEN;
    for (let d = baseHdg - 25; d <= baseHdg + 25; d += 5) {
      const x = L.cx + (d - hdgDeg) * pxPerHdgDeg;
      if (x < L.cx - hdgHalf || x > L.cx + hdgHalf) continue;
      if (((d % 10) + 10) % 10 !== 0) continue;
      const idx = (((d % 360) + 360) % 360) / 10;
      ctx.fillText(HDG_CARDINALS[idx]!, x, L.topTapeY - 9.5);
    }

    const hdgIdx = ((Math.round(hdgDeg) % 360) + 360) % 360;
    ctx.fillText(HDG_3DIGIT[hdgIdx]!, L.cx, L.topTapeY + 15.5);

    this.drawFidelityBanner(ctx, L.cx, L.topTapeY + 25, fidelity, tableWeight, frame, L.compact);

    // ==================== 3. 左右核心飞行数字（带字符串缓存，零热路径分配） ====================
    const spdInt = Math.round(airspeed);
    if (spdInt !== this.cachedSpdInt) {
      this.cachedSpdInt = spdInt;
      this.cachedSpdStr = String(spdInt);
    }
    const altInt = Math.round(altM);
    if (altInt !== this.cachedAltInt) {
      this.cachedAltInt = altInt;
      this.cachedAltStr = String(altInt);
    }
    const machKey = Math.round(mach * 100);
    if (machKey !== this.cachedMachKey) {
      this.cachedMachKey = machKey;
      this.cachedMachStr = `M  ${(machKey / 100).toFixed(2)}`;
    }
    const alphaKey = Math.round(alphaDeg * 10);
    if (alphaKey !== this.cachedAlphaKey) {
      this.cachedAlphaKey = alphaKey;
      this.cachedAlphaStr = `α  ${(alphaKey / 10).toFixed(1)}°`;
    }
    const nzKey = Math.round(nzG * 10);
    if (nzKey !== this.cachedNzKey) {
      this.cachedNzKey = nzKey;
      this.cachedNzStr = `Nz ${(nzKey / 10).toFixed(1)}G`;
    }
    const aglInt = Math.round(aglM);
    if (aglInt !== this.cachedAglInt) {
      this.cachedAglInt = aglInt;
      this.cachedAglStr = `AGL ${aglInt}m`;
    }
    const vsiInt = Math.round(vsiMS);
    if (vsiInt !== this.cachedVsiInt) {
      this.cachedVsiInt = vsiInt;
      this.cachedVsiStr = `VSI ${vsiInt >= 0 ? '+' : ''}${vsiInt}`;
    }

    this.setFont(L.fontMainNum);
    ctx.textAlign = 'right';
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(this.cachedSpdStr, L.leftX + L.boxW - 19, L.cy + 4);
    ctx.fillText(this.cachedAltStr, L.rightX + L.boxW - 13, L.cy + 4);

    this.setFont(L.fontUnit);
    ctx.fillStyle = HUD_GREEN_SOFT;
    ctx.fillText('m/s', L.leftX + L.boxW - 3, L.cy + 4);
    ctx.fillText('m', L.rightX + L.boxW - 3, L.cy + 4);

    const alphaAbs = Math.abs(alphaDeg);
    const alphaColor = alphaAbs > 28 ? HUD_RED : alphaAbs > 18 ? HUD_AMBER : HUD_GREEN;
    const nzAbs = Math.abs(nzG);
    const nzColor = nzAbs > 7.5 ? HUD_RED : nzAbs > 5.5 ? HUD_AMBER : HUD_GREEN;

    this.setFont(L.fontInfo);
    ctx.textAlign = 'left';

    const leftInfoY = L.cy + 28;
    ctx.fillStyle = HUD_CYAN;
    ctx.fillText(mode.toUpperCase(), L.leftX, L.cy - 22);
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(this.cachedMachStr, L.leftX, leftInfoY);
    ctx.fillStyle = alphaColor;
    ctx.fillText(this.cachedAlphaStr, L.leftX, leftInfoY + L.lh);
    ctx.fillStyle = nzColor;
    ctx.fillText(this.cachedNzStr, L.leftX, leftInfoY + L.lh * 2);

    const lowAltWarn = aglM < 150 && vsiMS < -12;
    const rightInfoY = L.cy + 28;
    ctx.fillStyle = lowAltWarn ? HUD_RED : HUD_GREEN;
    ctx.fillText(this.cachedAglStr, L.rightX, rightInfoY);
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(this.cachedVsiStr, L.rightX, rightInfoY + L.lh);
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
        strokeOutlined(ctx, boxColor, 1.35);

        this.setFont(L.fontSmall);
        ctx.textAlign = 'left';
        ctx.fillStyle = boxColor;
        const rngKey = Math.round(tactical.targetRangeM / 100);
        if (rngKey !== this.cachedRngKey) {
          this.cachedRngKey = rngKey;
          this.cachedRngStr = `${(rngKey / 10).toFixed(1)}km`;
        }
        ctx.fillText(this.cachedRngStr, tx + s + 5, ty - 2);
        ctx.fillStyle = HUD_GREEN_SOFT;
        const vcInt = Math.round(tactical.closureRateMS);
        if (vcInt !== this.cachedVcKey) {
          this.cachedVcKey = vcInt;
          this.cachedVcStr = `Vc ${vcInt >= 0 ? '+' : ''}${vcInt}`;
        }
        ctx.fillText(this.cachedVcStr, tx + s + 5, ty + 9);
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
      if (dlzX + 12 < W) {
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

        ctx.fillStyle = tactical.inNoEscapeZone ? 'rgba(245, 166, 35, 0.55)' : 'rgba(54, 255, 136, 0.28)';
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
          this.setFont(L.fontSmall);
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
    ctx.lineWidth = 1.5;
    ctx.strokeRect(L.cx - bw * 0.5, wy - bh * 0.5, bw, bh);

    this.setFont(L.fontInfo);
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
    const wKey = Math.round(tableWeight * 100);
    const fTextKey = `${fidelity}|${compact ? 1 : 0}|${wKey}`;
    if (fTextKey !== this.cachedFidelityTextKey) {
      this.cachedFidelityTextKey = fTextKey;
      const wStr = (wKey / 100).toFixed(2);
      this.cachedFidelityText = compact
        ? `${style.labelZh} w=${wStr}`
        : `${style.labelZh} / ${style.labelEn}  w=${wStr}`;
    }
    const text = this.cachedFidelityText;

    this.setFont(this.layout.fontSmall);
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
    ctx.strokeRect(snapHalf(left), snapHalf(y), Math.round(boxW), Math.round(boxH));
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
      this.setFont(this.layout.fontSmall);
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
    ctx.strokeStyle = 'rgba(54, 255, 136, 0.38)';
    ctx.lineWidth = 1;
    ctx.strokeRect(snapHalf(x), snapHalf(y), Math.round(w), Math.round(h));

    const r = compact ? 13 : 16;
    const rcx = x + r + 8;
    const rcy = y + h * 0.5;
    ctx.strokeStyle = 'rgba(54, 255, 136, 0.42)';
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
    this.setFont(this.layout.fontSmall);
    ctx.textAlign = 'left';
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(tvc.label, tx, y + (compact ? 12 : 15));
    const thrPct = Math.round(throttle * 100);
    const knInt = Math.round(thrustKn);
    const plaKey = `${thrPct}|${abLit ? 1 : 0}|${knInt}`;
    if (plaKey !== this.cachedPlaKey) {
      this.cachedPlaKey = plaKey;
      this.cachedPlaStr = `PLA ${thrPct}% ${abLit ? 'A/B' : 'MIL'} ${knInt}kN`;
    }
    ctx.fillStyle = abLit ? HUD_AMBER : '#b8f7cf';
    ctx.fillText(this.cachedPlaStr, tx, y + (compact ? 24 : 29));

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
    ctx.strokeStyle = 'rgba(54, 255, 136, 0.38)';
    ctx.lineWidth = 1;
    ctx.strokeRect(snapHalf(x), snapHalf(y), Math.round(w), Math.round(h));

    this.setFont(this.layout.fontSmall);
    ctx.textAlign = 'left';
    ctx.fillStyle = HUD_GREEN;
    ctx.fillText(`SMS (${vCount})`, x + 7, y + (compact ? 12 : 15));

    if (vCount === 0) {
      this.setFont(this.layout.fontTiny);
      ctx.fillStyle = '#8ea1b2';
      ctx.fillText('CLEAN CONFIG', x + 7, y + (compact ? 28 : 33));
      return;
    }

    this.setFont(this.layout.fontTiny);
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
