import {
  T_OFF_ACTIVE,
  T_OFF_POS_D,
  T_OFF_POS_E,
  T_OFF_POS_N,
  TF_F_AB_MASK,
  TF_F_ALPHA,
  TF_F_ALT,
  TF_F_FIDELITY,
  TF_F_GEAR_CONTACT,
  TF_F_MACH,
  TF_F_NZ,
  TF_F_POS_D,
  TF_F_POS_E,
  TF_F_POS_N,
  TF_TARGET_COUNT,
  TF_TARGETS_OFFSET,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_CPA_REACHED,
  V_FLAG_MOUNTED,
  V_OFF_BEST_CPA,
  V_OFF_FLAGS,
  V_OFF_POS_D,
  V_OFF_POS_E,
  V_OFF_POS_N,
  VEHICLE_BLOCK_STRIDE
} from '../worker/simProtocol.js';

const RAD2DEG = 180 / Math.PI;

export const FLIGHT_RECORDER_CAPACITY = 450; // 5Hz * 90s 零 GC 黑匣子
const SAMPLE_INTERVAL_SIM_SEC = 0.2;
const MAX_EVENTS = 28;

export interface FlightEvent {
  readonly timeSec: number;
  readonly kind: 'LAUNCH' | 'AB' | 'TAKEOFF' | 'MACH1' | 'POST_STALL' | 'CPA' | 'WARN';
  readonly label: string;
  readonly posN: number;
  readonly posE: number;
  readonly altM: number;
}

export interface FlightPeakStats {
  maxMach: number;
  maxNzG: number;
  minNzG: number;
  maxAlphaDeg: number;
  maxAltM: number;
  minCpaM: number;
  launchCount: number;
  durationSec: number;
}

const FID_COLORS = ['#2dd488', '#f0a429', '#4cc9e8', '#b287f5', '#64788a'];

/**
 * 零 GC 定长环形飞行黑匣子（TacView-Lite 数据层）：
 * 以 5Hz 后台持续记录载机、靶机与首枚离轨导弹的 3D NED 航迹与能量包线峰值。
 */
export class FlightRecorder {
  public readonly timeRing = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fPosN = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fPosE = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fAltM = new Float32Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fMach = new Float32Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fAlphaDeg = new Float32Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fNzG = new Float32Array(FLIGHT_RECORDER_CAPACITY);
  public readonly fFid = new Uint8Array(FLIGHT_RECORDER_CAPACITY);

  public readonly tActive = new Uint8Array(FLIGHT_RECORDER_CAPACITY);
  public readonly tPosN = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly tPosE = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly tAltM = new Float32Array(FLIGHT_RECORDER_CAPACITY);

  public readonly mActive = new Uint8Array(FLIGHT_RECORDER_CAPACITY);
  public readonly mPosN = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly mPosE = new Float64Array(FLIGHT_RECORDER_CAPACITY);
  public readonly mAltM = new Float32Array(FLIGHT_RECORDER_CAPACITY);

  public head = 0;
  public count = 0;
  public version = 0;
  public readonly events: FlightEvent[] = [];
  public readonly peaks: FlightPeakStats = {
    maxMach: 0,
    maxNzG: 1,
    minNzG: 1,
    maxAlphaDeg: 0,
    maxAltM: 0,
    minCpaM: -1,
    launchCount: 0,
    durationSec: 0
  };

  private lastSampledSimSec = -1;
  private startSimSec = -1;
  private prevAbLit = false;
  private prevWow = false;
  private prevMach1 = false;
  private prevPostStall = false;
  private seenReleasedMask = 0;
  private seenCpaMask = 0;

  public clear(): void {
    this.head = 0;
    this.count = 0;
    this.version++;
    this.events.length = 0;
    this.peaks.maxMach = 0;
    this.peaks.maxNzG = 1;
    this.peaks.minNzG = 1;
    this.peaks.maxAlphaDeg = 0;
    this.peaks.maxAltM = 0;
    this.peaks.minCpaM = -1;
    this.peaks.launchCount = 0;
    this.peaks.durationSec = 0;
    this.lastSampledSimSec = -1;
    this.startSimSec = -1;
    this.prevAbLit = false;
    this.prevWow = false;
    this.prevMach1 = false;
    this.prevPostStall = false;
    this.seenReleasedMask = 0;
    this.seenCpaMask = 0;
  }

  private pushEvent(ev: FlightEvent): void {
    if (this.events.length >= MAX_EVENTS) {
      this.events.shift();
    }
    this.events.push(ev);
    this.version++;
  }

  public pushFrame(frame: Float64Array): void {
    const t = frame[TF_TIME_SEC]!;
    if (this.lastSampledSimSec >= 0 && t < this.lastSampledSimSec - 0.5) {
      this.clear();
    }
    if (this.startSimSec < 0) {
      this.startSimSec = t;
    }

    const fN = frame[TF_F_POS_N]!;
    const fE = frame[TF_F_POS_E]!;
    const fAlt = frame[TF_F_ALT]!;
    const mach = frame[TF_F_MACH]!;
    const alphaDeg = frame[TF_F_ALPHA]! * RAD2DEG;
    const nzG = frame[TF_F_NZ]!;

    // 实时包线峰值更新（无频率损失）
    if (mach > this.peaks.maxMach) this.peaks.maxMach = mach;
    if (nzG > this.peaks.maxNzG) this.peaks.maxNzG = nzG;
    if (nzG < this.peaks.minNzG) this.peaks.minNzG = nzG;
    if (Math.abs(alphaDeg) > this.peaks.maxAlphaDeg) this.peaks.maxAlphaDeg = Math.abs(alphaDeg);
    if (fAlt > this.peaks.maxAltM) this.peaks.maxAltM = fAlt;
    this.peaks.durationSec = Math.max(0, t - this.startSimSec);

    // 战术事件边沿检测
    const abLit = Math.round(frame[TF_F_AB_MASK]!) !== 0;
    if (abLit && !this.prevAbLit) {
      this.pushEvent({ timeSec: t, kind: 'AB', label: '加力点火 A/B', posN: fN, posE: fE, altM: fAlt });
    }
    this.prevAbLit = abLit;

    const wow = Math.round(frame[TF_F_GEAR_CONTACT]!) > 0;
    if (this.prevWow && !wow && fAlt > 3) {
      this.pushEvent({ timeSec: t, kind: 'TAKEOFF', label: '离地起飞', posN: fN, posE: fE, altM: fAlt });
    }
    this.prevWow = wow;

    const mach1 = mach >= 1.02;
    if (mach1 && !this.prevMach1) {
      this.pushEvent({ timeSec: t, kind: 'MACH1', label: `突破音障 M${mach.toFixed(2)}`, posN: fN, posE: fE, altM: fAlt });
    }
    this.prevMach1 = mach1;

    const postStall = alphaDeg >= 55;
    if (postStall && !this.prevPostStall) {
      this.pushEvent({ timeSec: t, kind: 'POST_STALL', label: `大迎角 α=${alphaDeg.toFixed(0)}°`, posN: fN, posE: fE, altM: fAlt });
    }
    this.prevPostStall = postStall;

    const vCount = Math.round(frame[TF_VEHICLE_COUNT]!);
    let activeMissileBase = -1;
    for (let i = 0; i < vCount; i++) {
      const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
      const flags = Math.round(frame[base + V_OFF_FLAGS]!);
      const mounted = (flags & V_FLAG_MOUNTED) !== 0;
      const cpaReached = (flags & V_FLAG_CPA_REACHED) !== 0;
      const bit = 1 << i;
      if (!mounted) {
        activeMissileBase = base;
        if ((this.seenReleasedMask & bit) === 0) {
          this.seenReleasedMask |= bit;
          this.peaks.launchCount++;
          this.pushEvent({ timeSec: t, kind: 'LAUNCH', label: `发射验证弹 #${i + 1}`, posN: fN, posE: fE, altM: fAlt });
        }
        if (cpaReached && (this.seenCpaMask & bit) === 0) {
          this.seenCpaMask |= bit;
          const cpa = frame[base + V_OFF_BEST_CPA]!;
          if (cpa >= 0 && (this.peaks.minCpaM < 0 || cpa < this.peaks.minCpaM)) {
            this.peaks.minCpaM = cpa;
          }
          this.pushEvent({
            timeSec: t,
            kind: 'CPA',
            label: `CPA ${cpa >= 0 ? cpa.toFixed(1) : '--'}m`,
            posN: frame[base + V_OFF_POS_N]!,
            posE: frame[base + V_OFF_POS_E]!,
            altM: -frame[base + V_OFF_POS_D]!
          });
        }
      }
    }

    // 5Hz 降采样写入轨迹环形缓冲
    if (this.count > 0 && t - this.lastSampledSimSec < SAMPLE_INTERVAL_SIM_SEC) {
      return;
    }
    this.lastSampledSimSec = t;

    const idx = this.head;
    this.timeRing[idx] = t;
    this.fPosN[idx] = fN;
    this.fPosE[idx] = fE;
    this.fAltM[idx] = fAlt;
    this.fMach[idx] = mach;
    this.fAlphaDeg[idx] = alphaDeg;
    this.fNzG[idx] = nzG;
    this.fFid[idx] = Math.max(0, Math.min(4, Math.round(frame[TF_F_FIDELITY]!)));

    const tCount = Math.round(frame[TF_TARGET_COUNT]!);
    if (tCount > 0 && frame[TF_TARGETS_OFFSET + T_OFF_ACTIVE]! > 0.5) {
      this.tActive[idx] = 1;
      this.tPosN[idx] = frame[TF_TARGETS_OFFSET + T_OFF_POS_N]!;
      this.tPosE[idx] = frame[TF_TARGETS_OFFSET + T_OFF_POS_E]!;
      this.tAltM[idx] = -frame[TF_TARGETS_OFFSET + T_OFF_POS_D]!;
    } else {
      this.tActive[idx] = 0;
    }

    if (activeMissileBase >= 0) {
      this.mActive[idx] = 1;
      this.mPosN[idx] = frame[activeMissileBase + V_OFF_POS_N]!;
      this.mPosE[idx] = frame[activeMissileBase + V_OFF_POS_E]!;
      this.mAltM[idx] = -frame[activeMissileBase + V_OFF_POS_D]!;
    } else {
      this.mActive[idx] = 0;
    }

    this.head = (this.head + 1) % FLIGHT_RECORDER_CAPACITY;
    if (this.count < FLIGHT_RECORDER_CAPACITY) this.count++;
    this.version++;
  }
}

/**
 * TacView-Lite 双视图战术复盘画布（俯视 N-E 平面 + 侧视高度剖面）。
 * 仅在“复盘”抽屉页签打开时按需渲染，关闭抽屉零开销。
 */
export class DebriefCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly recorder: FlightRecorder;
  private width = 320;
  private height = 220;
  private dpr = 1;
  private lastVersion = -1;
  private dirty = true;

  constructor(canvas: HTMLCanvasElement, recorder: FlightRecorder) {
    this.canvas = canvas;
    this.recorder = recorder;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Failed to initialize DebriefCanvas');
    this.ctx = ctx;
    this.resize(canvas.clientWidth || 320, canvas.clientHeight || 220);
  }

  public resize(cssW: number, cssH: number): void {
    if (cssW <= 0 || cssH <= 0) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.width = cssW;
    this.height = cssH;
    this.canvas.width = Math.round(cssW * this.dpr);
    this.canvas.height = Math.round(cssH * this.dpr);
    this.dirty = true;
  }

  public render(): boolean {
    const rec = this.recorder;
    if (rec.version === this.lastVersion && !this.dirty) return false;
    this.lastVersion = rec.version;
    this.dirty = false;

    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    ctx.fillStyle = '#050a0d';
    ctx.fillRect(0, 0, W, H);

    const topH = Math.floor(H * 0.56);
    const botY = topH + 6;
    const botH = H - botY - 4;

    // 视图分隔线与标题
    ctx.strokeStyle = 'rgba(57, 255, 136, 0.22)';
    ctx.lineWidth = 1;
    ctx.strokeRect(4.5, 4.5, W - 9, topH - 6);
    ctx.strokeRect(4.5, botY + 0.5, W - 9, botH);

    ctx.font = '700 9px ui-monospace, monospace';
    ctx.fillStyle = '#39ff88';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('TOP-DOWN // 水平航迹 (N-E)', 10, 8);
    ctx.fillText('PROFILE // 高度剖面 (ALT-T)', 10, botY + 4);

    const count = rec.count;
    if (count < 2) {
      ctx.fillStyle = '#64788a';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('正在采集黑匣子飞行数据…', W * 0.5, H * 0.5);
      return true;
    }

    const start = (rec.head - count + FLIGHT_RECORDER_CAPACITY) % FLIGHT_RECORDER_CAPACITY;

    // 计算 N-E 包围盒与高度范围
    let minN = Infinity;
    let maxN = -Infinity;
    let minE = Infinity;
    let maxE = -Infinity;
    let minAlt = Infinity;
    let maxAlt = -Infinity;

    for (let i = 0; i < count; i++) {
      const idx = (start + i) % FLIGHT_RECORDER_CAPACITY;
      const fn = rec.fPosN[idx]!;
      const fe = rec.fPosE[idx]!;
      const fa = rec.fAltM[idx]!;
      if (fn < minN) minN = fn;
      if (fn > maxN) maxN = fn;
      if (fe < minE) minE = fe;
      if (fe > maxE) maxE = fe;
      if (fa < minAlt) minAlt = fa;
      if (fa > maxAlt) maxAlt = fa;

      if (rec.mActive[idx]) {
        const mn = rec.mPosN[idx]!;
        const me = rec.mPosE[idx]!;
        const ma = rec.mAltM[idx]!;
        if (mn < minN) minN = mn;
        if (mn > maxN) maxN = mn;
        if (me < minE) minE = me;
        if (me > maxE) maxE = me;
        if (ma < minAlt) minAlt = ma;
        if (ma > maxAlt) maxAlt = ma;
      }
      if (rec.tActive[idx]) {
        const tn = rec.tPosN[idx]!;
        const te = rec.tPosE[idx]!;
        const ta = rec.tAltM[idx]!;
        if (tn < minN) minN = tn;
        if (tn > maxN) maxN = tn;
        if (te < minE) minE = te;
        if (te > maxE) maxE = te;
        if (ta < minAlt) minAlt = ta;
        if (ta > maxAlt) maxAlt = ta;
      }
    }

    const spanN = Math.max(400, maxN - minN);
    const spanE = Math.max(400, maxE - minE);
    const span = Math.max(spanN, spanE) * 1.18;
    const midN = (minN + maxN) * 0.5;
    const midE = (minE + maxE) * 0.5;

    const plotTopX = 12;
    const plotTopY = 22;
    const plotTopW = W - 24;
    const plotTopH = topH - 28;
    const scaleTop = Math.min(plotTopW, plotTopH) / span;
    const cxTop = plotTopX + plotTopW * 0.5;
    const cyTop = plotTopY + plotTopH * 0.5;

    const mapTopX = (e: number) => cxTop + (e - midE) * scaleTop;
    const mapTopY = (n: number) => cyTop - (n - midN) * scaleTop;

    // 俯视十字参考线
    ctx.strokeStyle = 'rgba(76, 201, 232, 0.12)';
    ctx.beginPath();
    ctx.moveTo(plotTopX, cyTop);
    ctx.lineTo(plotTopX + plotTopW, cyTop);
    ctx.moveTo(cxTop, plotTopY);
    ctx.lineTo(cxTop, plotTopY + plotTopH);
    ctx.stroke();

    // 1. 目标航迹（红虚线）
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = '#ff6b7a';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    let startedT = false;
    let lastTx = 0;
    let lastTy = 0;
    for (let i = 0; i < count; i++) {
      const idx = (start + i) % FLIGHT_RECORDER_CAPACITY;
      if (!rec.tActive[idx]) continue;
      const x = mapTopX(rec.tPosE[idx]!);
      const y = mapTopY(rec.tPosN[idx]!);
      if (!startedT) {
        ctx.moveTo(x, y);
        startedT = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastTx = x;
      lastTy = y;
    }
    ctx.stroke();
    ctx.restore();
    if (startedT) {
      ctx.strokeStyle = '#ff5252';
      ctx.strokeRect(lastTx - 3.5, lastTy - 3.5, 7, 7);
    }

    // 2. 导弹航迹（琥珀亮线）
    ctx.strokeStyle = '#f0a429';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let startedM = false;
    for (let i = 0; i < count; i++) {
      const idx = (start + i) % FLIGHT_RECORDER_CAPACITY;
      if (!rec.mActive[idx]) continue;
      const x = mapTopX(rec.mPosE[idx]!);
      const y = mapTopY(rec.mPosN[idx]!);
      if (!startedM) {
        ctx.moveTo(x, y);
        startedM = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();

    // 3. 载机航迹（按保真度着色）
    ctx.lineWidth = 1.8;
    for (let i = 1; i < count; i++) {
      const prevIdx = (start + i - 1) % FLIGHT_RECORDER_CAPACITY;
      const idx = (start + i) % FLIGHT_RECORDER_CAPACITY;
      ctx.strokeStyle = FID_COLORS[rec.fFid[idx]!] ?? '#39ff88';
      ctx.beginPath();
      ctx.moveTo(mapTopX(rec.fPosE[prevIdx]!), mapTopY(rec.fPosN[prevIdx]!));
      ctx.lineTo(mapTopX(rec.fPosE[idx]!), mapTopY(rec.fPosN[idx]!));
      ctx.stroke();
    }
    const lastIdx = (start + count - 1) % FLIGHT_RECORDER_CAPACITY;
    ctx.fillStyle = '#39ff88';
    ctx.beginPath();
    ctx.arc(mapTopX(rec.fPosE[lastIdx]!), mapTopY(rec.fPosN[lastIdx]!), 3, 0, Math.PI * 2);
    ctx.fill();

    // 比例尺标注
    ctx.fillStyle = '#8ea1b2';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(`SPAN ${(span / 1000).toFixed(1)}km`, W - 10, 8);

    // ==================== 下方：高度剖面图（ALT vs TIME） ====================
    const altLow = Math.max(0, minAlt - 120);
    const altHigh = Math.max(altLow + 400, maxAlt + 180);
    const pLeft = 36;
    const pTop = botY + 18;
    const pW = Math.max(40, W - pLeft - 10);
    const pH = Math.max(24, botH - 24);
    const stepX = pW / Math.max(1, count - 1);
    const scaleAlt = pH / (altHigh - altLow);

    ctx.strokeStyle = 'rgba(57, 255, 136, 0.14)';
    ctx.beginPath();
    ctx.moveTo(pLeft, pTop);
    ctx.lineTo(pLeft + pW, pTop);
    ctx.moveTo(pLeft, pTop + pH * 0.5);
    ctx.lineTo(pLeft + pW, pTop + pH * 0.5);
    ctx.moveTo(pLeft, pTop + pH);
    ctx.lineTo(pLeft + pW, pTop + pH);
    ctx.stroke();

    ctx.fillStyle = '#6f8e83';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.font = '600 8px ui-monospace, monospace';
    ctx.fillText(`${Math.round(altHigh)}m`, pLeft - 4, pTop);
    ctx.fillText(`${Math.round(altLow)}m`, pLeft - 4, pTop + pH);

    // 导弹高度剖面
    ctx.strokeStyle = '#f0a429';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    let mProfStart = false;
    for (let i = 0; i < count; i++) {
      const idx = (start + i) % FLIGHT_RECORDER_CAPACITY;
      if (!rec.mActive[idx]) continue;
      const x = pLeft + i * stepX;
      const y = pTop + (altHigh - rec.mAltM[idx]!) * scaleAlt;
      if (!mProfStart) {
        ctx.moveTo(x, y);
        mProfStart = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();

    // 载机高度剖面
    ctx.strokeStyle = '#39ff88';
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    for (let i = 0; i < count; i++) {
      const idx = (start + i) % FLIGHT_RECORDER_CAPACITY;
      const x = pLeft + i * stepX;
      const y = pTop + (altHigh - rec.fAltM[idx]!) * scaleAlt;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    return true;
  }
}
