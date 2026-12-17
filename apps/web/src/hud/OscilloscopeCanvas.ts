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
  readonly extract: (frame: Float64Array) => number;
}

const RAD2DEG = 180 / Math.PI;

export const OSC_GROUPS: Readonly<
  Record<
    OscChannelGroup,
    {
      readonly title: string;
      readonly channels: readonly ChannelDef[];
      readonly defaultRange: readonly [number, number];
    }
  >
> = {
  attitude_loads: {
    title: '迎角 / 侧滑 / 法向过载',
    defaultRange: [-10, 35],
    channels: [
      { key: 'alpha', label: 'α', unit: '°', color: '#38bdf8', extract: (f) => f[TF_F_ALPHA]! * RAD2DEG },
      { key: 'beta', label: 'β', unit: '°', color: '#fbbf24', extract: (f) => f[TF_F_BETA]! * RAD2DEG },
      { key: 'nz', label: 'Nz', unit: 'G', color: '#34d399', extract: (f) => f[TF_F_NZ]! }
    ]
  },
  angular_rates: {
    title: '三轴角速率 p / q / r',
    defaultRange: [-45, 45],
    channels: [
      { key: 'p', label: 'p', unit: '°/s', color: '#f472b6', extract: (f) => f[TF_F_P]! * RAD2DEG },
      { key: 'q', label: 'q', unit: '°/s', color: '#38bdf8', extract: (f) => f[TF_F_Q]! * RAD2DEG },
      { key: 'r', label: 'r', unit: '°/s', color: '#fbbf24', extract: (f) => f[TF_F_R]! * RAD2DEG }
    ]
  },
  controls_tvc: {
    title: '气动舵面与 TVC 矢量偏角',
    defaultRange: [-25, 25],
    channels: [
      { key: 'de', label: 'δe', unit: '°', color: '#38bdf8', extract: (f) => f[TF_F_DELTA_E]! * RAD2DEG },
      { key: 'da', label: 'δa', unit: '°', color: '#34d399', extract: (f) => f[TF_F_DELTA_A]! * RAD2DEG },
      { key: 'dr', label: 'δr', unit: '°', color: '#fbbf24', extract: (f) => f[TF_F_DELTA_R]! * RAD2DEG },
      { key: 'tvc', label: 'TVC₀', unit: '°', color: '#c084fc', extract: (f) => f[TF_F_NOZZLE_0]! * RAD2DEG }
    ]
  },
  aero_ledger: {
    title: '气动分项账本（权重 w / 表系数 / 兜底系数）',
    defaultRange: [-1.5, 1.5],
    channels: [
      { key: 'w', label: 'w_tab', unit: '', color: '#34d399', extract: (f) => f[TF_L_WEIGHT]! },
      { key: 'cz_t', label: 'Cz_tab', unit: '', color: '#38bdf8', extract: (f) => f[TF_L_TABLE_CZ]! },
      { key: 'cz_f', label: 'Cz_fb', unit: '', color: '#f59e0b', extract: (f) => f[TF_L_FB_CZ]! },
      { key: 'cm_t', label: 'Cm_tab', unit: '', color: '#c084fc', extract: (f) => f[TF_L_TABLE_CM]! },
      { key: 'cm_f', label: 'Cm_fb', unit: '', color: '#fb7185', extract: (f) => f[TF_L_FB_CM]! }
    ]
  }
};

const FIDELITY_STRIPE_COLORS = [
  '#10b981', // 0: wind_tunnel
  '#f59e0b', // 1: synthetic_extension
  '#38bdf8', // 2: parametric_open
  '#c084fc', // 3: illustrative
  '#64748b' // 4: placeholder
];

const RING_CAPACITY = 300;
const MAX_STORED_CHANNELS = 15;

/**
 * 原生 Canvas 2D 环形缓冲多通道实时示波器（零 GC、独立于 React 状态更新）。
 * 同步记录全部 4 组通道与逐样本保真度来源带，切换观察通道时即时显示历史波形。
 */
export class OscilloscopeCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private width = 340;
  private height = 160;
  private dpr = 1;

  private activeGroup: OscChannelGroup = 'attitude_loads';

  // 环形缓冲区（一次性预分配全部通道）
  private readonly timeRing = new Float64Array(RING_CAPACITY);
  private readonly fidelityRing = new Uint8Array(RING_CAPACITY);
  private readonly dataRing = new Float32Array(MAX_STORED_CHANNELS * RING_CAPACITY);
  private head = 0;
  private count = 0;
  private lastSampledTimeSec = -1;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const context = canvas.getContext('2d');
    if (!context) {
      throw new Error('Failed to initialize 2D context for OscilloscopeCanvas');
    }
    this.ctx = context;
    this.resize(canvas.clientWidth || 340, canvas.clientHeight || 160);
  }

  public setChannelGroup(group: OscChannelGroup): void {
    this.activeGroup = group;
  }

  public getChannelGroup(): OscChannelGroup {
    return this.activeGroup;
  }

  public getSampleCount(): number {
    return this.count;
  }

  public clear(): void {
    this.head = 0;
    this.count = 0;
    this.lastSampledTimeSec = -1;
  }

  public resize(cssWidth: number, cssHeight: number): void {
    if (cssWidth <= 0 || cssHeight <= 0) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = cssWidth;
    this.height = cssHeight;
    this.canvas.width = Math.round(cssWidth * this.dpr);
    this.canvas.height = Math.round(cssHeight * this.dpr);
  }

  public pushFrame(frame: Float64Array): void {
    const t = frame[TF_TIME_SEC]!;
    if (t === this.lastSampledTimeSec && this.count > 0) return;
    if (t < this.lastSampledTimeSec - 0.5) {
      // 场景重启或快照大幅回退时清空历史波形
      this.clear();
    }
    this.lastSampledTimeSec = t;

    const idx = this.head;
    this.timeRing[idx] = t;
    this.fidelityRing[idx] = Math.max(0, Math.min(4, Math.round(frame[TF_F_FIDELITY]!)));

    // 固定 15 槽全通道采集（保证任意切换分组立即可见 5 秒历史）
    const d = this.dataRing;
    const C = RING_CAPACITY;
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

    this.head = (this.head + 1) % RING_CAPACITY;
    if (this.count < RING_CAPACITY) {
      this.count++;
    }
  }

  private getSlotIndicesForGroup(group: OscChannelGroup): readonly number[] {
    switch (group) {
      case 'attitude_loads':
        return [0, 1, 2];
      case 'angular_rates':
        return [3, 4, 5];
      case 'controls_tvc':
        return [6, 7, 8, 9];
      case 'aero_ledger':
        return [10, 11, 12, 13, 14];
    }
  }

  public render(): void {
    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // 深色航空示波背景
    ctx.fillStyle = '#07111c';
    ctx.fillRect(0, 0, W, H);

    const padLeft = 36;
    const padRight = 8;
    const padTop = 22;
    const padBottom = 18;
    const plotW = Math.max(40, W - padLeft - padRight);
    const plotH = Math.max(30, H - padTop - padBottom);

    const groupDef = OSC_GROUPS[this.activeGroup];
    const slots = this.getSlotIndicesForGroup(this.activeGroup);

    // 动态计算 Y 轴范围（带保底最小跨度避免微噪放大抖动）
    let yMin = groupDef.defaultRange[0];
    let yMax = groupDef.defaultRange[1];
    if (this.count > 1) {
      let obsMin = Infinity;
      let obsMax = -Infinity;
      const start = (this.head - this.count + RING_CAPACITY) % RING_CAPACITY;
      for (let s = 0; s < slots.length; s++) {
        const base = slots[s]! * RING_CAPACITY;
        for (let i = 0; i < this.count; i++) {
          const v = this.dataRing[base + ((start + i) % RING_CAPACITY)]!;
          if (Number.isFinite(v)) {
            if (v < obsMin) obsMin = v;
            if (v > obsMax) obsMax = v;
          }
        }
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

    // 网格与刻度
    ctx.strokeStyle = 'rgba(51, 84, 112, 0.38)';
    ctx.lineWidth = 1;
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.fillStyle = '#7c94ad';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    const gridRows = 4;
    for (let r = 0; r <= gridRows; r++) {
      const frac = r / gridRows;
      const y = padTop + frac * plotH;
      const val = yMax - frac * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.fillText(Math.abs(val) >= 10 ? val.toFixed(0) : val.toFixed(1), padLeft - 4, y);
    }

    // 零基准线
    if (yMin < 0 && yMax > 0) {
      const zeroY = padTop + ((yMax - 0) / (yMax - yMin)) * plotH;
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
      ctx.beginPath();
      ctx.moveTo(padLeft, zeroY);
      ctx.lineTo(padLeft + plotW, zeroY);
      ctx.stroke();
    }

    // 底部逐样本保真度来源色带（明确标记每一段波形的数据保真度来源）
    if (this.count > 1) {
      const start = (this.head - this.count + RING_CAPACITY) % RING_CAPACITY;
      const barY = padTop + plotH + 3;
      const barH = 5;
      const stepX = plotW / (RING_CAPACITY - 1);
      const xOffset = padLeft + (RING_CAPACITY - this.count) * stepX;

      let runStart = 0;
      let runCode = this.fidelityRing[start]!;
      for (let i = 1; i <= this.count; i++) {
        const code = i < this.count ? this.fidelityRing[(start + i) % RING_CAPACITY]! : -1;
        if (code !== runCode) {
          ctx.fillStyle = FIDELITY_STRIPE_COLORS[runCode] ?? '#64748b';
          const rx = xOffset + runStart * stepX;
          const rw = Math.max(1.5, (i - runStart) * stepX);
          ctx.fillRect(rx, barY, rw, barH);
          runStart = i;
          runCode = code;
        }
      }

      // 绘制各通道实时曲线
      const invSpan = 1 / (yMax - yMin);
      ctx.lineWidth = 1.65;
      for (let s = 0; s < slots.length; s++) {
        const ch = groupDef.channels[s]!;
        const base = slots[s]! * RING_CAPACITY;
        ctx.strokeStyle = ch.color;
        ctx.beginPath();
        for (let i = 0; i < this.count; i++) {
          const val = this.dataRing[base + ((start + i) % RING_CAPACITY)]!;
          const px = xOffset + i * stepX;
          const py = padTop + (yMax - val) * invSpan * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
    }

    // 顶部图例与最新实时读数
    ctx.font = '600 9.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let lx = padLeft;
    const latestIdx = (this.head - 1 + RING_CAPACITY) % RING_CAPACITY;
    for (let s = 0; s < slots.length; s++) {
      const ch = groupDef.channels[s]!;
      const curVal =
        this.count > 0 ? this.dataRing[slots[s]! * RING_CAPACITY + latestIdx]! : 0;
      const txt = `${ch.label}:${curVal.toFixed(this.activeGroup === 'aero_ledger' ? 2 : 1)}${ch.unit}`;
      ctx.fillStyle = ch.color;
      ctx.fillText(txt, lx, 11);
      lx += ctx.measureText(txt).width + 10;
    }

    // 底部右侧保真度色带说明
    ctx.font = '600 8.5px ui-sans-serif, system-ui, sans-serif';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'right';
    ctx.fillText('绿:风洞  橙:合成  紫:示意', W - 6, H - 5);
  }
}
