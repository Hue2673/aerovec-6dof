import type { GearControlInput } from '@aerovec/core';
import type { FighterPilotCommand } from '@aerovec/core/fcs';
import type { SimulationWorldSnapshot } from '@aerovec/core/world';
import type { ScenarioId, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';
import type {
  MainToWorkerMessage,
  RestoredSessionState,
  WorkerToMainMessage
} from './simProtocol.js';

export interface WorkerLike {
  onmessage: ((ev: { data: WorkerToMainMessage }) => void) | null;
  onerror: ((ev: { message?: string; error?: unknown }) => void) | null;
  postMessage(message: MainToWorkerMessage, transfer?: Transferable[]): void;
  terminate(): void;
}

export interface SimAlert {
  readonly id: number;
  readonly level: 'info' | 'warn' | 'error';
  readonly title: string;
  readonly message: string;
  readonly timestampMs: number;
}

export interface HotReloadReport {
  readonly ok: boolean;
  readonly active: boolean;
  readonly label?: string;
  readonly error?: string;
  readonly line?: number;
  readonly column?: number;
  readonly compileMs: number;
}

export interface SimClientCallbacks {
  readonly onReady?: (
    meta: ScenarioRuntimeMeta,
    restoredFromSnapshot: boolean,
    restoredSimTimeSec: number,
    restoredState?: RestoredSessionState
  ) => void;
  readonly onTelemetry?: (frame: Float64Array) => void;
  readonly onSnapshot?: (simTimeSec: number) => void;
  readonly onHotReloadResult?: (report: HotReloadReport) => void;
  readonly onVehicleReleased?: (vehicleId: string, releaseTimeSec: number) => void;
  readonly onAlert?: (alert: SimAlert) => void;
  readonly onWatchdogRecovered?: (info: {
    readonly recoveryCount: number;
    readonly restoredSimTimeSec: number;
  }) => void;
}

export interface SimClientOptions {
  readonly workerFactory?: () => WorkerLike;
  readonly pingIntervalMs?: number;
  readonly watchdogTimeoutMs?: number;
  readonly bindVisibilityListener?: boolean;
  readonly callbacks?: SimClientCallbacks;
}

export interface ScenarioLaunchConfig {
  readonly scenarioId: ScenarioId;
  readonly seed?: number;
  readonly enableDryden?: boolean;
  readonly noisySensors?: boolean;
}

const MAX_CONSECUTIVE_BOOT_RETRIES = 3;

function createDefaultWorker(): WorkerLike {
  return new Worker(new URL('./simWorker.ts', import.meta.url), {
    type: 'module'
  }) as unknown as WorkerLike;
}

/**
 * 主线程仿真客户端：
 * 1. 管理 Transferable ArrayBuffer 零拷贝乒乓双缓冲归还与 WeakMap 视图复用；
 * 2. 使用递增 sessionId 彻底隔离跨场景在途陈旧消息，防止切场景竞态串帧；
 * 3. 监听 document.visibilitychange：切后台立即暂停累加器与看门狗，回前台清零时间差；
 * 4. 心跳看门狗检测 Worker 死循环超时（含重建期启动超时防死锁）后立即 terminate 杀掉线程，
 *    自动重建新 Worker、按场景清单重建实体并调用 importSnapshot() 恢复最近 1Hz 现场、回退内置标杆飞控。
 */
export class SimClient {
  private readonly workerFactory: () => WorkerLike;
  private readonly pingIntervalMs: number;
  private readonly watchdogTimeoutMs: number;
  private readonly callbacks: SimClientCallbacks;

  private worker: WorkerLike | null = null;
  private disposed = false;

  // 当前主线程持有的乒乓缓冲（下帧到来时将上一帧缓冲零拷贝归还给 Worker）
  private currentBuffer: ArrayBuffer | null = null;
  private currentView: Float64Array | null = null;
  private readonly viewCache = new WeakMap<ArrayBuffer, Float64Array>();

  // 场景与控制状态缓存（用于看门狗重建后无缝恢复）
  private sessionId = 0;
  private launchConfig: ScenarioLaunchConfig = {
    scenarioId: 'f16_combat_cruise',
    seed: 202604,
    enableDryden: true,
    noisySensors: false
  };
  private latestMeta: ScenarioRuntimeMeta | null = null;
  private latestSnapshot: SimulationWorldSnapshot | null = null;
  private latestSnapshotJson: ArrayBuffer | null = null;
  private latestSnapshotSimSec = 0;
  private lastPilotCommand: FighterPilotCommand | null = null;
  private lastGearControl: GearControlInput | null = null;
  private paused = false;
  private timeScale = 1.0;
  private hidden = false;
  private customFcsActive = false;

  // 看门狗心跳与启动防死锁状态
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private pingSeq = 0;
  private pendingPingId: number | null = null;
  private pendingPingSentAtMs = 0;
  private lastPongAtMs = 0;
  private recoveryInProgress = false;
  private recoveryStartedAtMs = 0;
  private consecutiveBootFailures = 0;
  private pendingWatchdogRecovery = false;
  private watchdogRecoveryCount = 0;
  private alertSeq = 0;

  private readonly visibilityHandler: () => void;

  constructor(options: SimClientOptions = {}) {
    this.workerFactory = options.workerFactory ?? createDefaultWorker;
    this.pingIntervalMs = options.pingIntervalMs ?? 350;
    this.watchdogTimeoutMs = options.watchdogTimeoutMs ?? 1200;
    this.callbacks = options.callbacks ?? {};

    this.visibilityHandler = () => {
      if (typeof document === 'undefined') return;
      this.setVisibility(document.hidden);
    };

    if (options.bindVisibilityListener !== false && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.visibilityHandler);
      this.hidden = document.hidden;
    }
  }

  public getLatestFrame(): Float64Array | null {
    return this.currentView;
  }

  public getLatestMeta(): ScenarioRuntimeMeta | null {
    return this.latestMeta;
  }

  public getLatestSnapshot(): SimulationWorldSnapshot | null {
    if (this.latestSnapshot) return this.latestSnapshot;
    if (this.latestSnapshotJson) {
      try {
        const text = new TextDecoder().decode(new Uint8Array(this.latestSnapshotJson));
        this.latestSnapshot = JSON.parse(text) as SimulationWorldSnapshot;
        return this.latestSnapshot;
      } catch {
        return null;
      }
    }
    return null;
  }

  public getWatchdogRecoveryCount(): number {
    return this.watchdogRecoveryCount;
  }

  public isCustomFcsActive(): boolean {
    return this.customFcsActive;
  }

  public startScenario(config: ScenarioLaunchConfig): void {
    this.sessionId++;
    this.launchConfig = {
      scenarioId: config.scenarioId,
      seed: config.seed ?? 202604,
      enableDryden: config.enableDryden ?? true,
      noisySensors: config.noisySensors ?? false
    };
    this.latestSnapshot = null;
    this.latestSnapshotJson = null;
    this.latestSnapshotSimSec = 0;
    this.lastPilotCommand = null;
    this.lastGearControl = null;
    this.customFcsActive = false;
    this.paused = false;

    const wasRecovering = this.recoveryInProgress;
    this.recoveryInProgress = false;
    this.recoveryStartedAtMs = 0;
    this.pendingWatchdogRecovery = false;
    this.consecutiveBootFailures = 0;

    if (!this.worker || wasRecovering) {
      this.spawnWorker(false);
    } else {
      // 将当前持有的缓冲先归还并清空旧视图，避免新场景就绪前读取旧场景陈旧帧
      if (this.currentBuffer) {
        const prev = this.currentBuffer;
        this.currentBuffer = null;
        this.currentView = null;
        this.post({ type: 'recycleBuffer', buffer: prev }, [prev]);
      }
      this.sendInit(false);
    }
  }

  public restartCurrentScenario(): void {
    this.startScenario(this.launchConfig);
  }

  public setPilotCommand(command: FighterPilotCommand): void {
    this.lastPilotCommand = { ...command };
    this.post({ type: 'setPilotCommand', command: this.lastPilotCommand });
  }

  public setGearControl(control: GearControlInput): void {
    this.lastGearControl = { ...control };
    this.post({ type: 'setGearControl', control: this.lastGearControl });
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
    this.post({ type: 'setPaused', paused });
  }

  public setTimeScale(timeScale: number): void {
    this.timeScale = timeScale;
    this.post({ type: 'setTimeScale', timeScale });
  }

  public setVisibility(hidden: boolean): void {
    this.hidden = hidden;
    if (hidden) {
      this.pendingPingId = null;
    } else {
      this.lastPongAtMs = performance.now();
    }
    this.post({ type: 'setVisibility', hidden });
  }

  public releaseVehicle(vehicleId?: string): void {
    this.post({ type: 'releaseVehicle', vehicleId });
  }

  public hotReloadFcs(code: string, label?: string): void {
    this.post({ type: 'hotReloadFcs', code, label });
  }

  public resetFcs(): void {
    this.customFcsActive = false;
    this.post({ type: 'resetFcs' });
  }

  public requestSnapshot(): void {
    this.post({ type: 'requestSnapshot' });
  }

  public dispose(): void {
    this.disposed = true;
    this.stopWatchdog();
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.visibilityHandler);
    }
    if (this.worker) {
      this.worker.onmessage = null;
      this.worker.onerror = null;
      this.worker.terminate();
      this.worker = null;
    }
    this.currentBuffer = null;
    this.currentView = null;
  }

  private getOrCreateView(buf: ArrayBuffer): Float64Array {
    let view = this.viewCache.get(buf);
    if (!view) {
      view = new Float64Array(buf);
      this.viewCache.set(buf, view);
    }
    return view;
  }

  private emitAlert(level: SimAlert['level'], title: string, message: string): void {
    this.alertSeq++;
    this.callbacks.onAlert?.({
      id: this.alertSeq,
      level,
      title,
      message,
      timestampMs: Date.now()
    });
  }

  private post(msg: MainToWorkerMessage, transfer?: Transferable[]): void {
    if (!this.worker || this.disposed) return;
    if (transfer && transfer.length > 0) {
      this.worker.postMessage(msg, transfer);
    } else {
      this.worker.postMessage(msg);
    }
  }

  private spawnWorker(restoreFromSnapshot: boolean): void {
    if (this.disposed) return;
    if (this.worker) {
      this.worker.onmessage = null;
      this.worker.onerror = null;
      this.worker.terminate();
      this.worker = null;
    }
    this.currentBuffer = null;
    this.currentView = null;

    const w = this.workerFactory();
    this.worker = w;
    this.pendingPingId = null;
    this.lastPongAtMs = performance.now();

    w.onmessage = (ev) => {
      if (this.worker !== w || this.disposed) return;
      this.handleWorkerMessage(ev.data);
    };

    w.onerror = (ev) => {
      if (this.worker !== w || this.disposed) return;
      const errMsg = ev?.message || '仿真 Worker 发生未捕获异常';
      this.emitAlert('error', 'Worker 异常并自动恢复', `${errMsg}，正在从最近快照恢复。`);
      this.triggerWatchdogRecovery('Worker 异常崩溃');
    };

    this.sendInit(restoreFromSnapshot);
    this.startWatchdog();
  }

  private sendInit(restoreFromSnapshot: boolean): void {
    const snapJsonCopy =
      restoreFromSnapshot && this.latestSnapshotJson
        ? this.latestSnapshotJson.slice(0)
        : undefined;
    this.post(
      {
        type: 'init',
        sessionId: this.sessionId,
        scenarioId: this.launchConfig.scenarioId,
        seed: this.launchConfig.seed,
        enableDryden: this.launchConfig.enableDryden,
        noisySensors: this.launchConfig.noisySensors,
        snapshot: restoreFromSnapshot && !snapJsonCopy && this.latestSnapshot ? this.latestSnapshot : undefined,
        snapshotJson: snapJsonCopy,
        pilotCommand: this.lastPilotCommand ?? undefined,
        gearControl: this.lastGearControl ?? undefined,
        paused: this.paused,
        timeScale: this.timeScale
      },
      snapJsonCopy ? [snapJsonCopy] : undefined
    );
    if (this.hidden) {
      this.post({ type: 'setVisibility', hidden: true });
    }
  }

  private handleWorkerMessage(msg: WorkerToMainMessage): void {
    if (!msg || typeof msg !== 'object') return;

    // 过滤跨场景切换前在途的陈旧会话消息（pong 无 sessionId，始终放行）
    if (
      msg.type !== 'pong' &&
      msg.sessionId !== undefined &&
      msg.sessionId !== this.sessionId
    ) {
      if (msg.type === 'telemetry' && msg.buffer instanceof ArrayBuffer) {
        this.post({ type: 'recycleBuffer', buffer: msg.buffer }, [msg.buffer]);
      }
      return;
    }

    switch (msg.type) {
      case 'ready': {
        this.latestMeta = msg.meta;
        this.recoveryInProgress = false;
        this.recoveryStartedAtMs = 0;
        this.consecutiveBootFailures = 0;
        this.pendingPingId = null;
        this.lastPongAtMs = performance.now();
        if (msg.restoredFromSnapshot && msg.restoredState) {
          if (msg.restoredState.pilotCommand) {
            this.lastPilotCommand = { ...msg.restoredState.pilotCommand };
          }
          if (msg.restoredState.gearControl) {
            this.lastGearControl = { ...msg.restoredState.gearControl };
          }
        }
        this.callbacks.onReady?.(
          msg.meta,
          msg.restoredFromSnapshot,
          msg.restoredSimTimeSec,
          msg.restoredState
        );
        if (this.pendingWatchdogRecovery) {
          this.pendingWatchdogRecovery = false;
          this.callbacks.onWatchdogRecovered?.({
            recoveryCount: this.watchdogRecoveryCount,
            restoredSimTimeSec: msg.restoredSimTimeSec
          });
        }
        break;
      }
      case 'telemetry': {
        const incoming = msg.buffer;
        const prev = this.currentBuffer;
        this.currentBuffer = incoming;
        this.currentView = this.getOrCreateView(incoming);
        // 零拷贝将上一帧缓冲乒乓归还给 Worker
        if (prev && prev !== incoming) {
          this.post({ type: 'recycleBuffer', buffer: prev }, [prev]);
        }
        this.callbacks.onTelemetry?.(this.currentView);
        break;
      }
      case 'snapshot': {
        this.latestSnapshot = msg.snapshot ?? null;
        this.latestSnapshotJson = msg.snapshotJson ?? null;
        this.latestSnapshotSimSec = msg.simTimeSec;
        this.callbacks.onSnapshot?.(msg.simTimeSec);
        break;
      }
      case 'pong': {
        if (msg.id === this.pendingPingId) {
          this.pendingPingId = null;
        }
        this.lastPongAtMs = performance.now();
        break;
      }
      case 'hotReloadResult': {
        this.customFcsActive = msg.active;
        this.callbacks.onHotReloadResult?.({
          ok: msg.ok,
          active: msg.active,
          label: msg.label,
          error: msg.error,
          line: msg.line,
          column: msg.column,
          compileMs: msg.compileMs
        });
        break;
      }
      case 'runtimeError': {
        if (msg.revertedToBaseline) {
          this.customFcsActive = false;
          this.callbacks.onHotReloadResult?.({
            ok: false,
            active: false,
            error: `运行时异常已回退标杆飞控：${msg.message}`,
            line: msg.line,
            compileMs: 0
          });
        }
        this.emitAlert(
          'error',
          '自定义飞控运行时异常',
          `${msg.message}${msg.revertedToBaseline ? '（已自动回退内置标杆矢量飞控）' : ''}`
        );
        break;
      }
      case 'vehicleReleased': {
        this.callbacks.onVehicleReleased?.(msg.vehicleId, msg.releaseTimeSec);
        break;
      }
      case 'statusNotice': {
        this.emitAlert(msg.level, '仿真状态通知', msg.text);
        break;
      }
    }
  }

  private startWatchdog(): void {
    if (this.pingTimer !== null) return;
    this.pingTimer = setInterval(() => this.tickWatchdog(), this.pingIntervalMs);
  }

  private stopWatchdog(): void {
    if (this.pingTimer !== null) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  private tickWatchdog(): void {
    if (this.disposed || !this.worker || this.hidden) return;

    const now = performance.now();
    // 防止新拉起的恢复 Worker 在 ready 前卡死导致看门狗永久锁死
    if (this.recoveryInProgress) {
      const bootTimeoutMs = Math.max(this.watchdogTimeoutMs * 2, 250);
      if (now - this.recoveryStartedAtMs >= bootTimeoutMs) {
        if (this.consecutiveBootFailures < MAX_CONSECUTIVE_BOOT_RETRIES) {
          this.consecutiveBootFailures++;
          this.recoveryInProgress = false;
          this.triggerWatchdogRecovery('恢复 Worker 启动超时，自动降级重试');
        } else {
          this.recoveryInProgress = false;
          this.emitAlert(
            'error',
            'Worker 连续启动失败',
            '重建仿真线程多次超时，请点击“重置”重新初始化场景。'
          );
        }
      }
      return;
    }

    if (this.pendingPingId !== null) {
      const elapsed = now - this.pendingPingSentAtMs;
      if (elapsed >= this.watchdogTimeoutMs) {
        this.triggerWatchdogRecovery(`Worker 心跳超时 ${Math.round(elapsed)} ms（疑似飞控脚本死循环）`);
        return;
      }
      return;
    }

    this.pingSeq++;
    this.pendingPingId = this.pingSeq;
    this.pendingPingSentAtMs = now;
    this.post({ type: 'ping', id: this.pingSeq, sentAtMs: now });
  }

  /**
   * 立即 terminate 卡死 Worker，自动拉起新 Worker，按当前场景清单重建实体后调用
   * importSnapshot() 恢复最近 1Hz 现场，并回退内置标杆矢量飞控。
   */
  public triggerWatchdogRecovery(reason: string): void {
    if (this.disposed || this.recoveryInProgress) return;
    this.recoveryInProgress = true;
    this.recoveryStartedAtMs = performance.now();
    this.pendingWatchdogRecovery = true;
    this.watchdogRecoveryCount++;
    this.customFcsActive = false;

    const hasSnap = this.latestSnapshot !== null || this.latestSnapshotJson !== null;
    const snapTime = hasSnap ? this.latestSnapshotSimSec : 0;

    this.emitAlert(
      'error',
      '看门狗已终止卡死 Worker 并恢复现场',
      `${reason}。已立即 terminate 卡死线程并重建仿真世界${
        hasSnap ? `，正从最近 1 Hz 快照（t = ${snapTime.toFixed(2)} s）恢复飞行状态` : ''
      }，并自动回退至内置标杆矢量飞控。`
    );

    this.callbacks.onHotReloadResult?.({
      ok: false,
      active: false,
      error: `看门狗触发恢复：${reason}，已回退内置标杆飞控`,
      compileMs: 0
    });

    this.spawnWorker(hasSnap);
  }

  public getLastPongAgeMs(): number {
    return this.lastPongAtMs > 0 ? performance.now() - this.lastPongAtMs : 0;
  }
}
