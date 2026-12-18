import {
  TF_F_ALPHA,
  TF_F_BETA,
  TF_F_DELTA_A,
  TF_F_DELTA_E,
  TF_F_DELTA_R,
  TF_F_FIDELITY,
  TF_F_NOZZLE_0,
  TF_F_NZ,
  TF_F_P,
  TF_F_Q,
  TF_F_R,
  TF_L_FB_CM,
  TF_L_FB_CZ,
  TF_L_TABLE_CM,
  TF_L_TABLE_CZ,
  TF_L_WEIGHT,
  TF_TIME_SEC
} from '../worker/simProtocol.js';

export type OscChannelGroup =
  | 'attitude_loads'
  | 'angular_rates'
  | 'controls_tvc'
  | 'aero_ledger';

interface ChannelDef {
  readonly key: string;
  readonly label: string;
  readonly unit: string;
  readonly color: string;
}

const RAD2DEG = 180 / Math.PI;
const MIN_OSC_REDRAW_MS = 33; // 上限 30Hz 刷新，绝不抢占 3D/HUD 主线程帧预算

export const OSC_GROUPS: Readonly<
  Record<
    OscChannelGroup,
    {
      readonly title: string;
      readonly slots: readonly number[];
      readonly channels: readonly ChannelDef[];
      readonly defaultRange: readonly [number, number];
    }
  >
> = {
  attitude_loads: {
    title: '迎角 / 侧滑 / 法向过载',
    slots: [0, 1, 2],
    defaultRange: [-10, 35],
    channels: [
      { key: 'alpha', label: 'α', unit: '°', color: '#4cc9e8' },
      { key: 'beta', label: 'β', unit: '°', color: '#f0a429' },
      { key: 'nz', label: 'Nz', unit: 'G', color: '#39ff88' }
    ]
  },
  angular_rates: {
    title: '三轴角速率 p / q / r',
    slots: [3, 4, 5],
    defaultRange: [-45, 45],
    channels: [
      { key: 'p', label: 'p', unit: '°/s', color: '#f06464' },
      { key: 'q', label: 'q', unit: '°/s', color: '#4cc9e8' },
      { key: 'r', label: 'r', unit: '°/s', color: '#f0a429' }
    ]
  },
  controls_tvc: {
    title: '气动舵面与 TVC 矢量偏角',
    slots: [6, 7, 8, 9],
    defaultRange: [-25, 25],
    channels: [
      { key: 'de', label: 'δe', unit: '°', color: '#4cc9e8' },
      { key: 'da', label: 'δa', unit: '°', color: '#39ff88' },
      { key: 'dr', label: 'δr', unit: '°', color: '#f0a429' },
      { key: 'tvc', label: 'TVC', unit: '°', color: '#b287f5' }
    ]
  },
  aero_ledger: {
    title: '气动分项账本（权重 w / 表系数 / 兜底系数）',
    slots: [10, 11, 12, 13, 14],
    defaultRange: [-1.5, 1.5],
    channels: [
      { key: 'w', label: 'w', unit: '', color: '#39ff88' },
      { key: 'cz_t', label: 'CzT', unit: '', color: '#4cc9e8' },
      { key: 'cz_f', label: 'CzF', unit: '', color: '#f0a429' },
      { key: 'cm_t', label: 'CmT', unit: '', color: '#b287f5' },
      { key: 'cm_f', label: 'CmF', unit: '', color: '#f06464' }
    ]
  }
};

const FIDELITY_STRIPE_COLORS = [
  '#2dd488',
  '#f0a429',
  '#4cc9e8',
  '#b287f5',
  '#64788a'
];

export const OSC_RING_CAPACITY = 300;
const MAX_STORED_CHANNELS = 15;

export class OscilloscopeBuffer {
  public readonly timeRing = new Float64Array(OSC_RING_CAPACITY);
  public readonly fidelityRing = new Uint8Array(OSC_RING_CAPACITY);
  public readonly dataRing = new Float32Array(MAX_STORED_CHANNELS * OSC_RING_CAPACITY);
  public head = 0;
  public count = 0;
  public version = 0;
  private lastSampledTimeSec = -1;

  public getSampleCount(): number {
    return this.count;
  }

  public clear(): void {
    this.head = 0;
    this.count = 0;
    this.lastSampledTimeSec = -1;
    this.version++;
  }

  public pushFrame(frame: Float64Array): void {
    const t = frame[TF_TIME_SEC]!;
    if (t === this.lastSampledTimeSec && this.count > 0) return;
    if (t < this.lastSampledTimeSec - 0.5) {
      this.clear();
    }
    this.lastSampledTimeSec = t;

    const idx = this.head;
    this.timeRing[idx] = t;
    this.fidelityRing[idx] = Math.max(0, Math.min(4, Math.round(frame[TF_F_FIDELITY]!)));

    const d = this.dataRing;
    const C = OSC_RING_CAPACITY;
    d[0 * C + idx] = frame[TF_F_ALPHA]! * RAD2DEG;
    d[1 * C + idx] = frame[TF_F_BETA]! * RAD2DEG;
    d[2 * C + idx] = frame[TF_F_NZ]!;
    d[3 * C + idx] = frame[TF_F_P]! * RAD2DEG;
    d[4 * C + idx] = frame[TF_F_Q]! * RAD2DEG;
    d[5 * C + idx] = frame[TF_F_R]! * RAD2DEG;
    d[6 * C + idx] = frame[TF_F_DELTA_E]! * RAD2DEG;
    d[7 * C + idx] = frame[TF_F_DELTA_A]! * RAD2DEG;
    d[8 * C + idx] = frame[TF_F_DELTA_R]! * RAD2DEG;
    d[9 * C + idx] = frame[TF_F_NOZZLE_0]! * RAD2DEG;
    d[10 * C + idx] = frame[TF_L_WEIGHT]!;
    d[11 * C + idx] = frame[TF_L_TABLE_CZ]!;
    d[12 * C + idx] = frame[TF_L_FB_CZ]!;
    d[13 * C + idx] = frame[TF_L_TABLE_CM]!;
    d[14 * C + idx] = frame[TF_L_FB_CM]!;

    this.head = (this.head + 1) % OSC_RING_CAPACITY;
    if (this.count < OSC_RING_CAPACITY) {
      this.count++;
    }
    this.version++;
  }
}

/**
 * 离屏静态栅格缓存 + 30Hz 节流原生 Canvas 2D MFD 示波器：
 * - 背景、顶栏、4x5 栅格与四角卡口仅在 resize 时预绘制一次；
 * - 每帧 1 次 drawImage 复底，波形刷新限频 30Hz，抽屉关闭时完全零开销。
 */
export class OscilloscopeCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly buffer: OscilloscopeBuffer;
  private staticBgCanvas: HTMLCanvasElement | null = null;
  private width = 340;
  private height = 160;
  private dpr = 1;

  private activeGroup: OscChannelGroup = 'attitude_loads';
  private lastRenderedVersion = -1;
  private lastRenderedGroup: OscChannelGroup | null = null;
  private lastDrawWallMs = 0;
  private dirty = true;

  constructor(canvas: HTMLCanvasElement, sharedBuffer?: OscilloscopeBuffer) {
    this.canvas = canvas;
    this.buffer = sharedBuffer ?? new OscilloscopeBuffer();
    const context = canvas.getContext('2d');
    if (!context) {
      throw new Error('Failed to initialize 2D context for OscilloscopeCanvas');
    }
    this.ctx = context;
    this.resize(canvas.clientWidth || 340, canvas.clientHeight || 160);
  }

  public setChannelGroup(group: OscChannelGroup): void {
    if (this.activeGroup !== group) {
      this.activeGroup = group;
      this.dirty = true;
    }
  }

  public getChannelGroup(): OscChannelGroup {
    return this.activeGroup;
  }

  public getSampleCount(): number {
    return this.buffer.count;
  }

  public clear(): void {
    this.buffer.clear();
    this.dirty = true;
  }

  public pushFrame(frame: Float64Array): void {
    this.buffer.pushFrame(frame);
  }

  private rebuildStaticBackground(): void {
    if (typeof document === 'undefined') return;
    if (!this.staticBgCanvas) {
      this.staticBgCanvas = document.createElement('canvas');
    }
    this.staticBgCanvas.width = this.canvas.width;
    this.staticBgCanvas.height = this.canvas.height;
    const sctx = this.staticBgCanvas.getContext('2d');
    if (!sctx) return;

    const W = this.width;
    const H = this.height;
    const padLeft = 36;
    const padRight = 8;
    const padTop = 24;
    const padBottom = 19;
    const plotW = Math.max(40, W - padLeft - padRight);
    const plotH = Math.max(30, H - padTop - padBottom);

    sctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    sctx.fillStyle = '#050a0d';
    sctx.fillRect(0, 0, W, H);
    sctx.fillStyle = '#081116';
    sctx.fillRect(0, 0, W, 20);

    // 4x5 MFD 主栅格（一次性预绘）
    sctx.strokeStyle = 'rgba(57, 255, 136, 0.12)';
    sctx.lineWidth = 1;
    sctx.beginPath();
    for (let r = 0; r <= 4; r++) {
      const y = Math.round(padTop + (r / 4) * plotH) + 0.5;
      sctx.moveTo(padLeft, y);
      sctx.lineTo(padLeft + plotW, y);
    }
    for (let c = 0; c <= 5; c++) {
      const x = Math.round(padLeft + (c / 5) * plotW) + 0.5;
      sctx.moveTo(x, padTop);
      sctx.lineTo(x, padTop + plotH);
    }
    sctx.stroke();

    // 四角校准卡口
    sctx.strokeStyle = 'rgba(57, 255, 136, 0.36)';
    sctx.beginPath();
    sctx.moveTo(padLeft, padTop + 5);
    sctx.lineTo(padLeft, padTop);
    sctx.lineTo(padLeft + 5, padTop);
    sctx.moveTo(padLeft + plotW - 5, padTop);
    sctx.lineTo(padLeft + plotW, padTop);
    sctx.lineTo(padLeft + plotW, padTop + 5);
    sctx.moveTo(padLeft, padTop + plotH - 5);
    sctx.lineTo(padLeft, padTop + plotH);
    sctx.lineTo(padLeft + 5, padTop + plotH);
    sctx.moveTo(padLeft + plotW - 5, padTop + plotH);
    sctx.lineTo(padLeft + plotW, padTop + plotH);
    sctx.lineTo(padLeft + plotW, padTop + plotH - 5);
    sctx.stroke();

    // 静态标识与底部图例
    sctx.font = '700 8px ui-monospace, monospace';
    sctx.fillStyle = '#39ff88';
    sctx.textAlign = 'left';
    sctx.textBaseline = 'middle';
    sctx.fillText('MFD', 6, 10.5);

    sctx.font = '600 8px ui-monospace, monospace';
    sctx.fillStyle = '#6f8799';
    sctx.textAlign = 'right';
    sctx.fillText('WT:绿  SYN:琥珀  ILL:紫', W - 6, H - 5.5);
  }

  public resize(cssWidth: number, cssHeight: number): void {
    if (cssWidth <= 0 || cssHeight <= 0) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.25);
    this.width = cssWidth;
    this.height = cssHeight;
    this.canvas.width = Math.round(cssWidth * this.dpr);
    this.canvas.height = Math.round(cssHeight * this.dpr);
    this.rebuildStaticBackground();
    this.dirty = true;
  }

  public render(nowMs = performance.now()): boolean {
    const buf = this.buffer;
    if (
      buf.version === this.lastRenderedVersion &&
      this.activeGroup === this.lastRenderedGroup &&
      !this.dirty
    ) {
      return false;
    }
    if (!this.dirty && nowMs - this.lastDrawWallMs < MIN_OSC_REDRAW_MS) {
      return false;
    }

    this.lastRenderedVersion = buf.version;
    this.lastRenderedGroup = this.activeGroup;
    this.lastDrawWallMs = nowMs;
    this.dirty = false;

    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    if (this.staticBgCanvas) {
      ctx.drawImage(this.staticBgCanvas, 0, 0, W, H);
    } else {
      ctx.fillStyle = '#050a0d';
      ctx.fillRect(0, 0, W, H);
    }

    const padLeft = 36;
    const padRight = 8;
    const padTop = 24;
    const padBottom = 19;
    const plotW = Math.max(40, W - padLeft - padRight);
    const plotH = Math.max(30, H - padTop - padBottom);

    const groupDef = OSC_GROUPS[this.activeGroup];
    const slots = groupDef.slots;
    const count = buf.count;
    const head = buf.head;
    const dataRing = buf.dataRing;

    let yMin = groupDef.defaultRange[0];
    let yMax = groupDef.defaultRange[1];
    if (count > 1) {
      let obsMin = Infinity;
      let obsMax = -Infinity;
      const start = (head - count + OSC_RING_CAPACITY) % OSC_RING_CAPACITY;
      // 步进 2 采样估算 Y 轴范围，减半循环次数且足够精确
      for (let s = 0; s < slots.length; s++) {
        const base = slots[s]! * OSC_RING_CAPACITY;
        for (let i = 0; i < count; i += 2) {
          const v = dataRing[base + ((start + i) % OSC_RING_CAPACITY)]!;
          if (v < obsMin) obsMin = v;
          if (v > obsMax) obsMax = v;
        }
        const lastV = dataRing[base + ((start + count - 1) % OSC_RING_CAPACITY)]!;
        if (lastV < obsMin) obsMin = lastV;
        if (lastV > obsMax) obsMax = lastV;
      }
      if (Number.isFinite(obsMin) && Number.isFinite(obsMax)) {
        const minSpan = this.activeGroup === 'aero_ledger' ? 1.2 : 10;
        const pad = Math.max((obsMax - obsMin) * 0.18, minSpan * 0.25);
        yMin = Math.min(obsMin - pad, yMin * 0.35);
        yMax = Math.max(obsMax + pad, yMax * 0.35);
        if (yMax - yMin < minSpan) {
          const mid = 0.5 * (yMax + yMin);
          yMin = mid - minSpan * 0.5;
          yMax = mid + minSpan * 0.5;
        }
      }
    }

    // 纵轴刻度数值
    ctx.font = '600 8.5px ui-monospace, monospace';
    ctx.fillStyle = '#6f8e83';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let r = 0; r <= 4; r++) {
      const frac = r / 4;
      const y = Math.round(padTop + frac * plotH) + 0.5;
      const val = yMax - frac * (yMax - yMin);
      ctx.fillText(Math.abs(val) >= 10 ? val.toFixed(0) : val.toFixed(1), padLeft - 4, y);
    }

    if (yMin < 0 && yMax > 0) {
      const zeroY = Math.round(padTop + ((yMax - 0) / (yMax - yMin)) * plotH) + 0.5;
      ctx.strokeStyle = 'rgba(130, 176, 160, 0.34)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, zeroY);
      ctx.lineTo(padLeft + plotW, zeroY);
      ctx.stroke();
    }

    if (count > 1) {
      const start = (head - count + OSC_RING_CAPACITY) % OSC_RING_CAPACITY;
      const barY = padTop + plotH + 3;
      const barH = 4;
      const stepX = plotW / (OSC_RING_CAPACITY - 1);
      const xOffset = padLeft + (OSC_RING_CAPACITY - count) * stepX;

      let runStart = 0;
      let runCode = buf.fidelityRing[start]!;
      for (let i = 1; i <= count; i++) {
        const code = i < count ? buf.fidelityRing[(start + i) % OSC_RING_CAPACITY]! : -1;
        if (code !== runCode) {
          ctx.fillStyle = FIDELITY_STRIPE_COLORS[runCode] ?? '#64788a';
          const rx = xOffset + runStart * stepX;
          const rw = Math.max(1.5, (i - runStart) * stepX);
          ctx.fillRect(rx, barY, rw, barH);
          runStart = i;
          runCode = code;
        }
      }

      const scaleY = plotH / (yMax - yMin);
      ctx.lineWidth = 1.5;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      for (let s = 0; s < slots.length; s++) {
        const ch = groupDef.channels[s]!;
        const base = slots[s]! * OSC_RING_CAPACITY;
        ctx.strokeStyle = ch.color;
        ctx.beginPath();
        let lastPx = xOffset;
        let lastPy = padTop;
        for (let i = 0; i < count; i++) {
          const val = dataRing[base + ((start + i) % OSC_RING_CAPACITY)]!;
          const px = xOffset + i * stepX;
          const py = padTop + (yMax - val) * scaleY;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          lastPx = px;
          lastPy = py;
        }
        ctx.stroke();

        ctx.fillStyle = ch.color;
        ctx.beginPath();
        ctx.arc(lastPx, lastPy, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.font = '700 9.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const latestIdx = (head - 1 + OSC_RING_CAPACITY) % OSC_RING_CAPACITY;
    const colW = Math.min(82, (W - padLeft - 4) / Math.max(1, slots.length));
    const decimals = this.activeGroup === 'aero_ledger' ? 2 : 1;
    for (let s = 0; s < slots.length; s++) {
      const ch = groupDef.channels[s]!;
      const curVal = count > 0 ? dataRing[slots[s]! * OSC_RING_CAPACITY + latestIdx]! : 0;
      ctx.fillStyle = ch.color;
      ctx.fillText(`${ch.label}:${curVal.toFixed(decimals)}${ch.unit}`, padLeft + s * colW, 10.5);
    }

    return true;
  }
}
