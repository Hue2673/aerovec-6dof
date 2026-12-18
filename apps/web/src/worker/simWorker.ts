/// <reference lib="webworker" />

import type {
  FighterRuntimeView,
  SimulationWorld,
  TargetRuntimeView,
  VehicleRuntimeView
} from '@aerovec/core/world';
import {
  buildWorldForScenario,
  type ScenarioId,
  type ScenarioRuntimeMeta
} from '../scenarios/assetCatalog.js';
import { compileSandboxedFcs } from './fcsSandbox.js';
import {
  packTelemetryFrame,
  TELEMETRY_FRAME_BYTES,
  type MainToWorkerMessage,
  type RestoredSessionState,
  type WorkerToMainMessage
} from './simProtocol.js';

const workerScope = self as unknown as DedicatedWorkerGlobalScope;
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

const FRAME_INTERVAL_MS = 16;
const MAX_TICKS_PER_FRAME = 14;
const MAX_WALL_MS_PER_FRAME = 13.5;
const SNAPSHOT_INTERVAL_SIM_SEC = 1.0;

let world: SimulationWorld | null = null;
let currentMeta: ScenarioRuntimeMeta | null = null;
let currentSessionId = 0;
let paused = false;
let hidden = false;
let timeScale = 1.0;
let customFcsActive = false;

let lastWallMs = 0;
let accumulatorSec = 0;
let lastSnapshotSimSec = 0;
let frameSeq = 0;
let physMsPerSimSecEma = 25;
let lastBatchTicks = 0;
let lastBatchMs = 0;
let protectiveSlowMo = false;
let simSpeedRatio = 1.0;

let timerHandle: ReturnType<typeof setInterval> | null = null;

// 双缓冲 Transferable 池（初始 2 块，主线程读取后乒乓归还）与零 GC 视图缓存
let bufferPool: ArrayBuffer[] = [
  new ArrayBuffer(TELEMETRY_FRAME_BYTES),
  new ArrayBuffer(TELEMETRY_FRAME_BYTES)
];
const viewCache = new WeakMap<ArrayBuffer, Float64Array>();

function getFrameView(buf: ArrayBuffer): Float64Array {
  let view = viewCache.get(buf);
  if (!view) {
    view = new Float64Array(buf);
    viewCache.set(buf, view);
  }
  return view;
}

// 预分配视图列表与帧头草稿对象，彻底消除 60Hz 热路径堆分配
const vehicleViewsScratch: VehicleRuntimeView[] = [];
const targetViewsScratch: TargetRuntimeView[] = [];
const headerScratch = {
  seq: 0,
  timeSec: 0,
  simSpeedRatio: 1,
  paused: false,
  protectiveSlowMo: false,
  physMsPerSimSec: 25,
  customFcsActive: false,
  scenarioIndex: 0,
  wallTimeMs: 0,
  lastBatchTicks: 0,
  lastBatchMs: 0
};

function postMsg(msg: WorkerToMainMessage, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    workerScope.postMessage(msg, transfer);
  } else {
    workerScope.postMessage(msg);
  }
}

function emitSnapshotNow(): void {
  if (!world) return;
  lastSnapshotSimSec = world.timeSec;
  // 直接转移 textEncoder.encode() 底层完整 ArrayBuffer（零冗余 .slice 拷贝），彻底消除主线程结构化克隆开销
  const encoded = textEncoder.encode(JSON.stringify(world.exportSnapshot()));
  const buf =
    encoded.byteOffset === 0 && encoded.byteLength === encoded.buffer.byteLength
      ? encoded.buffer
      : encoded.buffer.slice(encoded.byteOffset, encoded.byteOffset + encoded.byteLength);
  postMsg(
    {
      type: 'snapshot',
      sessionId: currentSessionId,
      snapshotJson: buf,
      simTimeSec: world.timeSec
    },
    [buf]
  );
}

function emitTelemetryNow(wallNowMs: number): void {
  if (!world || !currentMeta) return;
  const buf = bufferPool.pop();
  if (!buf) {
    // 主线程尚未归还双缓冲，跳过本帧避免无界堆分配
    return;
  }

  const fighterView: FighterRuntimeView = world.getFighterRuntimeView(currentMeta.fighterId);

  vehicleViewsScratch.length = 0;
  for (let i = 0; i < currentMeta.vehicleIds.length; i++) {
    vehicleViewsScratch.push(world.getVehicleRuntimeView(currentMeta.vehicleIds[i]!));
  }

  targetViewsScratch.length = 0;
  for (let i = 0; i < currentMeta.targetIds.length; i++) {
    targetViewsScratch.push(world.getTargetRuntimeView(currentMeta.targetIds[i]!));
  }

  frameSeq++;
  headerScratch.seq = frameSeq;
  headerScratch.timeSec = world.timeSec;
  headerScratch.simSpeedRatio = paused ? 0 : simSpeedRatio;
  headerScratch.paused = paused;
  headerScratch.protectiveSlowMo = protectiveSlowMo;
  headerScratch.physMsPerSimSec = physMsPerSimSecEma;
  headerScratch.customFcsActive = customFcsActive;
  headerScratch.scenarioIndex = currentMeta.scenarioIndex;
  headerScratch.wallTimeMs = wallNowMs;
  headerScratch.lastBatchTicks = lastBatchTicks;
  headerScratch.lastBatchMs = lastBatchMs;

  packTelemetryFrame(
    getFrameView(buf),
    headerScratch,
    fighterView,
    vehicleViewsScratch,
    targetViewsScratch
  );

  postMsg({ type: 'telemetry', sessionId: currentSessionId, buffer: buf }, [buf]);
}

function stepLoop(): void {
  const now = performance.now();
  if (!world || !currentMeta) {
    lastWallMs = now;
    return;
  }

  if (hidden || paused) {
    // 后台或暂停期间停止 60Hz 空发遥测帧，降低移动设备待机功耗与主线程唤醒
    lastWallMs = now;
    accumulatorSec = 0;
    return;
  }

  const rawDtSec = Math.max(0, (now - lastWallMs) / 1000);
  lastWallMs = now;
  // 限幅单次墙钟跨度，防止唤醒尖峰导致追帧卡死
  const dtWallSec = Math.min(rawDtSec, 0.08);
  accumulatorSec += dtWallSec * timeScale;

  const dtMaster = world.masterDtSec;
  const batchStart = performance.now();
  let ticks = 0;

  while (accumulatorSec >= dtMaster && ticks < MAX_TICKS_PER_FRAME) {
    world.stepMasterTick();
    accumulatorSec -= dtMaster;
    ticks++;
    if (ticks >= 4 && performance.now() - batchStart >= MAX_WALL_MS_PER_FRAME) {
      break;
    }
  }

  const batchElapsedMs = performance.now() - batchStart;
  lastBatchTicks = ticks;
  lastBatchMs = batchElapsedMs;

  if (ticks > 0) {
    const simulatedSec = ticks * dtMaster;
    const instantMsPerSimSec = batchElapsedMs / simulatedSec;
    physMsPerSimSecEma = physMsPerSimSecEma * 0.85 + instantMsPerSimSec * 0.15;
  }

  // 若仍积压超过 2.5 个主拍，说明当前设备算力不足，自动进入保护性慢放并清零积压防螺旋卡死
  if (accumulatorSec > dtMaster * 2.5) {
    protectiveSlowMo = true;
    simSpeedRatio = dtWallSec > 1e-4 ? (ticks * dtMaster) / dtWallSec : 0;
    accumulatorSec = 0;
  } else {
    protectiveSlowMo = false;
    simSpeedRatio = timeScale;
  }

  // 约 1 Hz 回传纯 JSON 完整快照供主线程看门狗秒杀后精确恢复
  if (world.timeSec - lastSnapshotSimSec >= SNAPSHOT_INTERVAL_SIM_SEC) {
    emitSnapshotNow();
  }

  emitTelemetryNow(now);
}

function ensureLoopRunning(): void {
  if (timerHandle === null) {
    lastWallMs = performance.now();
    timerHandle = setInterval(stepLoop, FRAME_INTERVAL_MS);
  }
}

function handleInit(msg: Extract<MainToWorkerMessage, { type: 'init' }>): void {
  const built = buildWorldForScenario(msg.scenarioId as ScenarioId, {
    seed: msg.seed,
    enableDryden: msg.enableDryden,
    noisySensors: msg.noisySensors
  });

  world = built.world;
  currentMeta = built.meta;
  currentSessionId = msg.sessionId ?? 0;
  customFcsActive = false;
  paused = msg.paused ?? false;
  timeScale = msg.timeScale ?? 1.0;
  accumulatorSec = 0;
  lastWallMs = performance.now();
  protectiveSlowMo = false;
  simSpeedRatio = paused ? 0 : timeScale;
  frameSeq = 0;
  physMsPerSimSecEma = 25;

  // 仅当缓冲池为空时补足 2 块，避免同 Worker 重切场景时与主线程归还的旧缓冲叠加膨胀
  while (bufferPool.length < 2) {
    bufferPool.push(new ArrayBuffer(TELEMETRY_FRAME_BYTES));
  }
  if (bufferPool.length > 2) {
    bufferPool.length = 2;
  }

  let restoredFromSnapshot = false;
  let restoredState: RestoredSessionState | undefined;
  const incomingSnap =
    msg.snapshot ??
    (msg.snapshotJson
      ? (JSON.parse(textDecoder.decode(new Uint8Array(msg.snapshotJson))) as ReturnType<
          SimulationWorld['exportSnapshot']
        >)
      : undefined);

  if (incomingSnap) {
    try {
      world.importSnapshot(incomingSnap);
      restoredFromSnapshot = true;
      const fighterSnap = incomingSnap.fighters.find((f) => f.id === currentMeta!.fighterId);
      const releasedVehicleIds = incomingSnap.vehicles
        .filter((v) => !v.mounted)
        .map((v) => v.id);
      restoredState = {
        releasedVehicleIds,
        pilotCommand: fighterSnap?.pilotCommand,
        gearControl: fighterSnap?.gearControl
      };
    } catch (err) {
      postMsg({
        type: 'statusNotice',
        sessionId: currentSessionId,
        level: 'warn',
        text: `快照恢复校验失败，已重置当前场景：${err instanceof Error ? err.message : String(err)}`
      });
    }
  }

  if (!restoredFromSnapshot) {
    if (msg.pilotCommand) {
      world.setFighterPilotCommand(currentMeta.fighterId, msg.pilotCommand);
    }
    if (msg.gearControl) {
      world.setFighterGearControl(currentMeta.fighterId, msg.gearControl);
    }
  }

  postMsg({
    type: 'ready',
    sessionId: currentSessionId,
    scenarioId: currentMeta.scenarioId,
    restoredFromSnapshot,
    restoredSimTimeSec: world.timeSec,
    meta: currentMeta,
    restoredState
  });

  emitSnapshotNow();
  emitTelemetryNow(performance.now());
  ensureLoopRunning();
}

workerScope.onmessage = (event: MessageEvent<MainToWorkerMessage>) => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;

  switch (msg.type) {
    case 'init': {
      handleInit(msg);
      break;
    }
    case 'recycleBuffer': {
      if (msg.buffer instanceof ArrayBuffer && msg.buffer.byteLength === TELEMETRY_FRAME_BYTES) {
        if (bufferPool.length < 2) {
          bufferPool.push(msg.buffer);
        }
      }
      break;
    }
    case 'setPilotCommand': {
      if (world && currentMeta) {
        world.setFighterPilotCommand(currentMeta.fighterId, msg.command);
        if (paused) {
          emitTelemetryNow(performance.now());
        }
      }
      break;
    }
    case 'setGearControl': {
      if (world && currentMeta) {
        world.setFighterGearControl(currentMeta.fighterId, msg.control);
        if (paused) {
          emitTelemetryNow(performance.now());
        }
      }
      break;
    }
    case 'setPaused': {
      paused = msg.paused;
      lastWallMs = performance.now();
      accumulatorSec = 0;
      if (paused) {
        protectiveSlowMo = false;
        simSpeedRatio = 0;
      }
      emitTelemetryNow(lastWallMs);
      break;
    }
    case 'setTimeScale': {
      timeScale = Math.max(0.1, Math.min(4.0, msg.timeScale));
      break;
    }
    case 'setVisibility': {
      hidden = msg.hidden;
      lastWallMs = performance.now();
      accumulatorSec = 0;
      if (!hidden) {
        emitTelemetryNow(lastWallMs);
      }
      break;
    }
    case 'releaseVehicle': {
      if (!world || !currentMeta) break;
      let targetVehId = msg.vehicleId;
      if (!targetVehId) {
        for (const vid of currentMeta.vehicleIds) {
          const v = world.getVehicleRuntimeView(vid);
          if (v.mounted) {
            targetVehId = vid;
            break;
          }
        }
      }
      if (!targetVehId) {
        postMsg({
          type: 'statusNotice',
          sessionId: currentSessionId,
          level: 'warn',
          text: '当前载机无剩余挂载验证弹可发射。'
        });
        break;
      }
      try {
        const res = world.releaseVehicle(targetVehId);
        postMsg({
          type: 'vehicleReleased',
          sessionId: currentSessionId,
          vehicleId: res.vehicleId,
          releaseTimeSec: res.releaseTimeSec
        });
        emitSnapshotNow();
        emitTelemetryNow(performance.now());
      } catch (err) {
        postMsg({
          type: 'statusNotice',
          sessionId: currentSessionId,
          level: 'warn',
          text: `发射失败：${err instanceof Error ? err.message : String(err)}`
        });
      }
      break;
    }
    case 'hotReloadFcs': {
      if (!world || !currentMeta) break;
      const fighterId = currentMeta.fighterId;
      const sid = currentSessionId;
      const compiled = compileSandboxedFcs(msg.code, (runtimeErr) => {
        if (world && sid === currentSessionId) {
          world.setFighterFcsOverride(fighterId, null);
        }
        if (sid === currentSessionId) {
          customFcsActive = false;
          postMsg({
            type: 'runtimeError',
            sessionId: sid,
            source: 'fcs',
            message: runtimeErr instanceof Error ? runtimeErr.message : String(runtimeErr),
            revertedToBaseline: true
          });
        }
      });

      if (!compiled.ok || !compiled.hook) {
        postMsg({
          type: 'hotReloadResult',
          sessionId: currentSessionId,
          ok: false,
          active: customFcsActive,
          label: msg.label,
          error: compiled.error ?? '未知编译错误',
          line: compiled.line,
          column: compiled.column,
          compileMs: compiled.compileMs
        });
        break;
      }

      // 热重载前先保存一份最新快照，确保若新脚本死循环可回到热重载前最近状态
      emitSnapshotNow();
      world.setFighterFcsOverride(fighterId, compiled.hook);
      customFcsActive = true;
      postMsg({
        type: 'hotReloadResult',
        sessionId: currentSessionId,
        ok: true,
        active: true,
        label: msg.label,
        compileMs: compiled.compileMs
      });
      break;
    }
    case 'resetFcs': {
      if (world && currentMeta) {
        world.setFighterFcsOverride(currentMeta.fighterId, null);
        customFcsActive = false;
        postMsg({
          type: 'hotReloadResult',
          sessionId: currentSessionId,
          ok: true,
          active: false,
          label: '标杆矢量飞控（内置）',
          compileMs: 0
        });
      }
      break;
    }
    case 'requestSnapshot': {
      emitSnapshotNow();
      break;
    }
    case 'ping': {
      postMsg({
        type: 'pong',
        id: msg.id,
        sentAtMs: msg.sentAtMs,
        workerTimeMs: performance.now()
      });
      break;
    }
  }
};
