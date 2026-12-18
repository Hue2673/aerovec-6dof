import type { TacticalState } from '../tactical/MissionDirector.js';
import {
  TF_F_AB_MASK,
  TF_F_ALPHA,
  TF_F_MACH,
  TF_F_QBAR,
  TF_F_SPOOL,
  TF_F_THROTTLE,
  TF_PAUSED
} from '../worker/simProtocol.js';

const RAD2DEG = 180 / Math.PI;

/**
 * 纯 Web Audio API 机载程序化声学与语音告警引擎（零外部音频资源、零依赖）：
 * - 涡扇 N2 高频啸叫 + 核心喷流噪声 + >82% 加力低频爆燃轰鸣 + 大迎角失速抖振；
 * - 红外/雷达导引头追踪 Growl 音 -> 进入 DLZ 射击窗口高频锁定音；
 * - Betty 机载告警提示音与可选语音播报（PULL UP / OVER-G / MISSILE AWAY / TARGET HIT）；
 * - 默认静音待用户点击解锁，在无头浏览器或禁用音频环境下安全降级零报错。
 */
export class AvionicsAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private turbineOsc: OscillatorNode | null = null;
  private turbineGain: GainNode | null = null;
  private jetFilter: BiquadFilterNode | null = null;
  private jetGain: GainNode | null = null;
  private abFilter: BiquadFilterNode | null = null;
  private abGain: GainNode | null = null;
  private buffetGain: GainNode | null = null;
  private seekerOsc: OscillatorNode | null = null;
  private seekerGain: GainNode | null = null;

  private enabled = false;
  private disposed = false;
  private lastWarnBeepMs = 0;
  private lastSpeechMs = 0;
  private lastSpokenKey = '';
  private prevCpaHits = 0;

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setEnabled(next: boolean): boolean {
    if (this.disposed) return false;
    if (next === this.enabled) return this.enabled;

    if (!next) {
      this.enabled = false;
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.04);
      }
      return false;
    }

    if (!this.ensureGraph()) {
      this.enabled = false;
      return false;
    }

    try {
      if (this.ctx && this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(0.32, this.ctx.currentTime, 0.08);
      }
      this.enabled = true;
    } catch {
      this.enabled = false;
    }
    return this.enabled;
  }

  private ensureGraph(): boolean {
    if (this.ctx) return true;
    if (typeof window === 'undefined') return false;
    const AudioCtx =
      window.AudioContext ??
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return false;

    try {
      const ctx = new AudioCtx();
      const master = ctx.createGain();
      master.gain.value = 0;
      master.connect(ctx.destination);

      // 1. 共享 2 秒程序化白噪声缓冲（供喷流/加力/抖振共用，仅分配一次）
      const noiseLen = Math.floor(ctx.sampleRate * 2);
      const noiseBuf = ctx.createBuffer(1, noiseLen, ctx.sampleRate);
      const ch = noiseBuf.getChannelData(0);
      let seed = 0x51a7c3;
      for (let i = 0; i < noiseLen; i++) {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        ch[i] = (seed / 0xffffffff) * 2 - 1;
      }

      const noiseSrc = ctx.createBufferSource();
      noiseSrc.buffer = noiseBuf;
      noiseSrc.loop = true;

      // 2. 涡扇喷流通道（带通）
      const jetFilter = ctx.createBiquadFilter();
      jetFilter.type = 'bandpass';
      jetFilter.frequency.value = 420;
      jetFilter.Q.value = 0.7;
      const jetGain = ctx.createGain();
      jetGain.gain.value = 0;
      noiseSrc.connect(jetFilter);
      jetFilter.connect(jetGain);
      jetGain.connect(master);

      // 3. 加力爆燃重低音通道（低通）
      const abFilter = ctx.createBiquadFilter();
      abFilter.type = 'lowpass';
      abFilter.frequency.value = 145;
      const abGain = ctx.createGain();
      abGain.gain.value = 0;
      noiseSrc.connect(abFilter);
      abFilter.connect(abGain);
      abGain.connect(master);

      // 4. 大迎角失速气动抖振通道
      const buffetFilter = ctx.createBiquadFilter();
      buffetFilter.type = 'bandpass';
      buffetFilter.frequency.value = 68;
      buffetFilter.Q.value = 2.4;
      const buffetGain = ctx.createGain();
      buffetGain.gain.value = 0;
      noiseSrc.connect(buffetFilter);
      buffetFilter.connect(buffetGain);
      buffetGain.connect(master);

      noiseSrc.start();

      // 5. 涡扇压气机 N2 高频啸叫
      const turbineOsc = ctx.createOscillator();
      turbineOsc.type = 'triangle';
      turbineOsc.frequency.value = 320;
      const turbineFilter = ctx.createBiquadFilter();
      turbineFilter.type = 'lowpass';
      turbineFilter.frequency.value = 1200;
      const turbineGain = ctx.createGain();
      turbineGain.gain.value = 0;
      turbineOsc.connect(turbineFilter);
      turbineFilter.connect(turbineGain);
      turbineGain.connect(master);
      turbineOsc.start();

      // 6. 导引头 Growl / 锁定音
      const seekerOsc = ctx.createOscillator();
      seekerOsc.type = 'sawtooth';
      seekerOsc.frequency.value = 195;
      const seekerFilter = ctx.createBiquadFilter();
      seekerFilter.type = 'bandpass';
      seekerFilter.frequency.value = 920;
      seekerFilter.Q.value = 3.2;
      const seekerGain = ctx.createGain();
      seekerGain.gain.value = 0;
      seekerOsc.connect(seekerFilter);
      seekerFilter.connect(seekerGain);
      seekerGain.connect(master);
      seekerOsc.start();

      this.ctx = ctx;
      this.masterGain = master;
      this.turbineOsc = turbineOsc;
      this.turbineGain = turbineGain;
      this.jetFilter = jetFilter;
      this.jetGain = jetGain;
      this.abFilter = abFilter;
      this.abGain = abGain;
      this.buffetGain = buffetGain;
      this.seekerOsc = seekerOsc;
      this.seekerGain = seekerGain;
      return true;
    } catch {
      return false;
    }
  }

  public playLaunchCue(): void {
    if (!this.enabled || !this.ctx || !this.masterGain) return;
    try {
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.exponentialRampToValueAtTime(75, now + 0.35);
      gain.gain.setValueAtTime(0.42, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.4);
      this.speak('missile_away', 'Missile away', 1200);
    } catch {
      // ignore audio errors
    }
  }

  public update(frame: Float64Array | null, tactical: TacticalState): void {
    if (!this.enabled || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    if (!frame || frame[TF_PAUSED]! > 0.5 || (typeof document !== 'undefined' && document.hidden)) {
      this.masterGain.gain.setTargetAtTime(0, now, 0.05);
      return;
    }
    this.masterGain.gain.setTargetAtTime(0.32, now, 0.08);

    const spool = Math.max(0, Math.min(1, frame[TF_F_SPOOL]!));
    const throttle = Math.max(0, Math.min(1, frame[TF_F_THROTTLE]!));
    const abLit = Math.round(frame[TF_F_AB_MASK]!) !== 0;
    const mach = frame[TF_F_MACH]!;
    const qbarKpa = frame[TF_F_QBAR]! / 1000;
    const alphaAbs = Math.abs(frame[TF_F_ALPHA]! * RAD2DEG);

    // 涡扇啸叫频率与音量
    this.turbineOsc?.frequency.setTargetAtTime(200 + spool * 620 + mach * 90, now, 0.06);
    this.turbineGain?.gain.setTargetAtTime(0.03 + spool * 0.07, now, 0.06);

    // 核心喷流 + 气动风噪
    const jetLevel = 0.06 + throttle * 0.22 + Math.min(0.16, qbarKpa * 0.003);
    this.jetFilter?.frequency.setTargetAtTime(280 + throttle * 560 + mach * 280, now, 0.06);
    this.jetGain?.gain.setTargetAtTime(jetLevel, now, 0.06);

    // 加力低频爆燃
    this.abFilter?.frequency.setTargetAtTime(abLit ? 165 + throttle * 60 : 110, now, 0.05);
    this.abGain?.gain.setTargetAtTime(abLit ? 0.42 : 0.0, now, 0.06);

    // 大迎角失速抖振（α > 16° 渐强）
    const buffet = alphaAbs > 16 ? Math.min(0.35, ((alphaAbs - 16) / 28) * 0.35) : 0;
    this.buffetGain?.gain.setTargetAtTime(buffet, now, 0.05);

    // 导引头 Growl / 高频锁定音
    if (tactical.remainingVehicles > 0 && tactical.hasTarget && tactical.boresightDeg < 35) {
      const locked = tactical.shootCue;
      this.seekerOsc?.frequency.setTargetAtTime(locked ? 860 : 190, now, 0.04);
      this.seekerGain?.gain.setTargetAtTime(locked ? 0.065 : 0.028, now, 0.05);
    } else {
      this.seekerGain?.gain.setTargetAtTime(0, now, 0.05);
    }

    // 告警提示音与 Betty 语音播报
    const wallMs = performance.now();
    if (tactical.warningLevel === 'warning' && wallMs - this.lastWarnBeepMs > 700) {
      this.lastWarnBeepMs = wallMs;
      this.playAttentionBeep(tactical.pullUp ? 980 : 760);
      this.speak(
        tactical.pullUp ? 'pull_up' : 'over_g',
        tactical.pullUp ? 'Pull up' : 'Over G',
        2600
      );
    } else if (tactical.cpaHitCount > this.prevCpaHits) {
      this.prevCpaHits = tactical.cpaHitCount;
      this.playAttentionBeep(1240);
      this.speak('target_hit', 'Target hit', 2000);
    }
    if (tactical.cpaHitCount === 0) {
      this.prevCpaHits = 0;
    }
  }

  private playAttentionBeep(freqHz: number): void {
    if (!this.ctx || !this.masterGain) return;
    try {
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(freqHz, now);
      osc.frequency.setValueAtTime(freqHz * 0.78, now + 0.08);
      gain.gain.setValueAtTime(0.16, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.17);
      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.18);
    } catch {
      // ignore
    }
  }

  private speak(key: string, phrase: string, cooldownMs: number): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const now = performance.now();
    if (key === this.lastSpokenKey && now - this.lastSpeechMs < cooldownMs) return;
    this.lastSpokenKey = key;
    this.lastSpeechMs = now;
    try {
      const synth = window.speechSynthesis;
      if (synth.speaking) return;
      const u = new SpeechSynthesisUtterance(phrase);
      u.lang = 'en-US';
      u.rate = 1.15;
      u.pitch = 1.05;
      u.volume = 0.75;
      synth.speak(u);
    } catch {
      // ignore in headless browsers
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.enabled = false;
    try {
      this.turbineOsc?.stop();
      this.seekerOsc?.stop();
      void this.ctx?.close();
    } catch {
      // ignore
    }
    this.ctx = null;
    this.masterGain = null;
    this.turbineOsc = null;
    this.turbineGain = null;
    this.jetFilter = null;
    this.jetGain = null;
    this.abFilter = null;
    this.abGain = null;
    this.buffetGain = null;
    this.seekerOsc = null;
    this.seekerGain = null;
  }
}
