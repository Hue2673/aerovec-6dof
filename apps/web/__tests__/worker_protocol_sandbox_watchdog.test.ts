import { describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import { quatFromEulerZYX } from '@aerovec/core';
import {
  ALL_SCENARIOS,
  buildWorldForScenario,
  PROVENANCE_ASSET_COUNT
} from '../src/scenarios/assetCatalog.js';
import { compileSandboxedFcs, FCS_TEMPLATES } from '../src/worker/fcsSandbox.js';
import {
  fidelityFromCode,
  packTelemetryFrame,
  TELEMETRY_FRAME_BYTES,
  TELEMETRY_FRAME_FLOATS,
  TF_F_ALT,
  TF_F_FIDELITY,
  TF_F_MACH,
  TF_F_NOZZLE_COUNT,
  TF_F_POS_D,
  TF_F_POS_E,
  TF_F_POS_N,
  TF_L_WEIGHT,
  TF_SEQ,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_MOUNTED,
  V_OFF_FLAGS,
  type MainToWorkerMessage,
  type WorkerToMainMessage
} from '../src/worker/simProtocol.js';
import { SimClient, type WorkerLike } from '../src/worker/simClient.js';
import { nedDeltaToThree, nedQuatToThree } from '../src/render/FlightScene.js';

describe('Phase 4 Web: Asset Catalog, Transferable Protocol, sucrase Sandbox & Watchdog', () => {
  it('1. Loads all 14 JSON assets across all 5 scenarios and packs zero-copy Float64 telemetry frames', () => {
    expect(PROVENANCE_ASSET_COUNT).toBe(14);
    expect(ALL_SCENARIOS.length).toBe(5);

    const f16 = buildWorldForScenario('f16_combat_cruise', { enableDryden: true });
    f16.world.advanceSeconds(0.1);

    const buf = new ArrayBuffer(TELEMETRY_FRAME_BYTES);
    const frame = new Float64Array(buf);
    expect(frame.length).toBe(TELEMETRY_FRAME_FLOATS);

    const fighterView = f16.world.getFighterRuntimeView(f16.meta.fighterId);
    const vehViews = f16.meta.vehicleIds.map((id) => f16.world.getVehicleRuntimeView(id));
    const tgtViews = f16.meta.targetIds.map((id) => f16.world.getTargetRuntimeView(id));

    packTelemetryFrame(
      frame,
      {
        seq: 7,
        timeSec: f16.world.timeSec,
        simSpeedRatio: 1,
        paused: false,
        protectiveSlowMo: false,
        physMsPerSimSec: 24,
        customFcsActive: false,
        scenarioIndex: f16.meta.scenarioIndex,
        wallTimeMs: 100,
        lastBatchTicks: 7,
        lastBatchMs: 0.4
      },
      fighterView,
      vehViews,
      tgtViews
    );

    expect(frame[TF_SEQ]).toBe(7);
    expect(frame[TF_TIME_SEC]).toBeCloseTo(0.1, 6);
    expect(frame[TF_F_ALT]).toBeGreaterThan(2950);
    expect(frame[TF_F_MACH]).toBeCloseTo(0.48, 1);
    expect(frame[TF_F_POS_N]).toBeGreaterThan(10);
    expect(Math.abs(frame[TF_F_POS_E]!)).toBeLessThan(20);
    expect(frame[TF_F_POS_D]).toBeCloseTo(-frame[TF_F_ALT]!, 6);
    expect(fidelityFromCode(frame[TF_F_FIDELITY]!)).toBe('wind_tunnel');
    expect(frame[TF_L_WEIGHT]).toBeGreaterThan(0.95);
    expect(frame[TF_VEHICLE_COUNT]).toBe(2);
    expect(Math.round(frame[TF_VEHICLES_OFFSET + V_OFF_FLAGS]!) & V_FLAG_MOUNTED).toBe(V_FLAG_MOUNTED);

    // 验证超声速场景直接命中 synthetic_extension，HARV / Su-35 命中 illustrative
    const sup = buildWorldForScenario('f16_supersonic_dash');
    sup.world.advanceSeconds(0.05);
    expect(sup.world.getFighterRuntimeView(sup.meta.fighterId).activeFidelity).toBe('synthetic_extension');

    const su35 = buildWorldForScenario('su35_canted_tvc');
    su35.world.advanceSeconds(0.05);
    const suView = su35.world.getFighterRuntimeView(su35.meta.fighterId);
    expect(suView.activeFidelity).toBe('illustrative');
    expect(suView.nozzleAxisCount).toBe(2);
    expect(suView.engineCount).toBe(2);
    expect(frame[TF_F_NOZZLE_COUNT]).toBe(2);
  });

  it('2. sucrase FCS sandbox compiles TS/JS, enforces actuator clamps, shadows globals, and reports syntax/runtime errors', () => {
    const built = buildWorldForScenario('f16_combat_cruise', { enableDryden: false });

    // (a) 编译并注入高阻尼改参模板 + 极端输出限幅测试
    const clampTestCode = `
      function stepFcs(state: SandboxFcsState, baseline: SandboxFcsOutput, out: SandboxFcsOutput): void {
        // 验证敏感全局对象已被遮蔽
        if (typeof fetch !== 'undefined' || typeof self !== 'undefined' || typeof postMessage !== 'undefined') {
          throw new Error('Sandbox escape detected');
        }
        // 故意输出超限舵偏，验证内核与沙盒双层物理限幅
        out.deltaECmdRad = 9.9;
        out.deltaACmdRad = Number.NaN;
        out.throttleCmd = 2.5;
      }
    `;
    const compiled = compileSandboxedFcs(clampTestCode);
    expect(compiled.ok).toBe(true);
    expect(compiled.hook).toBeDefined();

    built.world.setFighterFcsOverride(built.meta.fighterId, compiled.hook!);
    built.world.advanceSeconds(0.2);
    const view = built.world.getFighterRuntimeView(built.meta.fighterId);
    // F-16 elevator maxPos = 25 deg = 0.43633 rad
    expect(view.deltaERad).toBeLessThanOrEqual(0.437);
    expect(view.deltaERad).toBeGreaterThan(0.1);
    expect(Number.isFinite(view.deltaARad)).toBe(true);
    expect(view.throttle).toBeLessThanOrEqual(1.0);

    // (b) 语法错误返回行号诊断
    const badSyntax = compileSandboxedFcs('function stepFcs(state {\n  return;\n}');
    expect(badSyntax.ok).toBe(false);
    expect(badSyntax.error).toBeTruthy();

    // (c) 运行时异常触发回退回调而不崩溃仿真世界
    const onRuntimeErr = vi.fn();
    const throwing = compileSandboxedFcs(
      'function stepFcs() { throw new Error("intentional fcs fault"); }',
      onRuntimeErr
    );
    expect(throwing.ok).toBe(true);
    built.world.setFighterFcsOverride(built.meta.fighterId, throwing.hook!);
    built.world.advanceSeconds(0.05);
    expect(onRuntimeErr).toHaveBeenCalledTimes(1);

    // (d) 所有内置预设模板均可经 sucrase 正常编译
    for (const tpl of FCS_TEMPLATES) {
      const res = compileSandboxedFcs(tpl.code);
      expect(res.ok, `Template ${tpl.id} failed: ${res.error}`).toBe(true);
    }
  });

  it('3. SimClient handles Transferable ping-pong recycling, visibility suspend, and watchdog terminate + 1Hz snapshot restore', async () => {
    const createdWorkers: Array<{
      terminated: boolean;
      hangPings: boolean;
      receivedMessages: MainToWorkerMessage[];
      recycledCount: number;
      emit: (msg: WorkerToMainMessage) => void;
    }> = [];

    const workerFactory = (): WorkerLike => {
      let worldRef: ReturnType<typeof buildWorldForScenario> | null = null;
      const record = {
        terminated: false,
        hangPings: false,
        receivedMessages: [] as MainToWorkerMessage[],
        recycledCount: 0,
        emit: (_msg: WorkerToMainMessage) => {}
      };
      createdWorkers.push(record);

      const mockWorker: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: MainToWorkerMessage) {
          record.receivedMessages.push(msg);
          if (msg.type === 'recycleBuffer') {
            record.recycledCount++;
            return;
          }
          if (msg.type === 'ping') {
            if (!record.hangPings) {
              mockWorker.onmessage?.({
                data: {
                  type: 'pong',
                  id: msg.id,
                  sentAtMs: msg.sentAtMs,
                  workerTimeMs: performance.now()
                }
              });
            }
            return;
          }
          if (msg.type === 'init') {
            worldRef = buildWorldForScenario(msg.scenarioId, {
              seed: msg.seed,
              enableDryden: msg.enableDryden,
              noisySensors: msg.noisySensors
            });
            let restored = false;
            if (msg.snapshot) {
              worldRef.world.importSnapshot(msg.snapshot);
              restored = true;
            }
            mockWorker.onmessage?.({
              data: {
                type: 'ready',
                scenarioId: msg.scenarioId,
                restoredFromSnapshot: restored,
                restoredSimTimeSec: worldRef.world.timeSec,
                meta: worldRef.meta
              }
            });
            // 推演 1.05s 并回传 1Hz 快照与双帧遥测
            if (!restored) {
              worldRef.world.advanceSeconds(1.05);
              mockWorker.onmessage?.({
                data: {
                  type: 'snapshot',
                  snapshot: worldRef.world.exportSnapshot(),
                  simTimeSec: worldRef.world.timeSec
                }
              });
            }
            const sendFrame = (seq: number) => {
              const buf = new ArrayBuffer(TELEMETRY_FRAME_BYTES);
              const fView = worldRef!.world.getFighterRuntimeView(worldRef!.meta.fighterId);
              packTelemetryFrame(
                new Float64Array(buf),
                {
                  seq,
                  timeSec: worldRef!.world.timeSec,
                  simSpeedRatio: 1,
                  paused: false,
                  protectiveSlowMo: false,
                  physMsPerSimSec: 22,
                  customFcsActive: false,
                  scenarioIndex: worldRef!.meta.scenarioIndex,
                  wallTimeMs: 0,
                  lastBatchTicks: 7,
                  lastBatchMs: 0.3
                },
                fView,
                worldRef!.meta.vehicleIds.map((id) => worldRef!.world.getVehicleRuntimeView(id)),
                worldRef!.meta.targetIds.map((id) => worldRef!.world.getTargetRuntimeView(id))
              );
              mockWorker.onmessage?.({ data: { type: 'telemetry', buffer: buf } });
            };
            sendFrame(1);
            sendFrame(2);
          }
        },
        terminate() {
          record.terminated = true;
        }
      };

      record.emit = (msg: WorkerToMainMessage) => {
        mockWorker.onmessage?.({ data: msg });
      };
      return mockWorker;
    };

    const alerts: string[] = [];
    let recoveredInfo: { recoveryCount: number; restoredSimTimeSec: number } | null = null;

    const client = new SimClient({
      workerFactory,
      pingIntervalMs: 30,
      watchdogTimeoutMs: 90,
      bindVisibilityListener: false,
      callbacks: {
        onAlert: (a) => alerts.push(a.title),
        onWatchdogRecovered: (info) => {
          recoveredInfo = info;
        }
      }
    });

    client.startScenario({ scenarioId: 'f16_combat_cruise' });

    // 1. 验证双缓冲乒乓归还（收到第 2 帧后已归还第 1 帧缓冲）
    expect(createdWorkers.length).toBe(1);
    expect(createdWorkers[0]!.recycledCount).toBe(1);
    expect(client.getLatestSnapshot()?.timeSec).toBeCloseTo(1.05, 5);

    // 2. 验证 visibilitychange 切后台挂起不触发误杀
    client.setVisibility(true);
    createdWorkers[0]!.hangPings = true;
    await new Promise((r) => setTimeout(r, 140));
    expect(createdWorkers[0]!.terminated).toBe(false);
    expect(client.getWatchdogRecoveryCount()).toBe(0);

    // 3. 切回前台后 Worker 仍卡死 -> 看门狗应立即 terminate、重建新 Worker 并从 1.05s 快照恢复
    client.setVisibility(false);
    await new Promise((r) => setTimeout(r, 220));

    expect(createdWorkers[0]!.terminated).toBe(true);
    expect(createdWorkers.length).toBe(2);
    expect(client.getWatchdogRecoveryCount()).toBe(1);
    expect(recoveredInfo).not.toBeNull();
    expect(recoveredInfo!.restoredSimTimeSec).toBeCloseTo(1.05, 5);
    expect(client.getLatestFrame()?.[TF_TIME_SEC]).toBeCloseTo(1.05, 5);
    expect(client.isCustomFcsActive()).toBe(false);
    expect(alerts.some((t) => t.includes('看门狗'))).toBe(true);

    client.dispose();
  });

  it('4. NED/FRD to Three.js Y-up coordinate and quaternion transforms preserve exact orientation', () => {
    const v = nedDeltaToThree(100, 25, -3000, new THREE.Vector3());
    expect(v.x).toBe(25);
    expect(v.y).toBe(3000);
    expect(v.z).toBe(-100);

    // 机头朝正北 (-Z) 右偏 90° -> 应指向正东 (+X)
    const qYaw = new Float64Array(4);
    quatFromEulerZYX(qYaw, 0, 0, Math.PI / 2, 0);
    const tqYaw = nedQuatToThree(qYaw[0]!, qYaw[1]!, qYaw[2]!, qYaw[3]!, new THREE.Quaternion());
    const noseYaw = new THREE.Vector3(0, 0, -1).applyQuaternion(tqYaw);
    expect(noseYaw.x).toBeCloseTo(1, 6);
    expect(noseYaw.y).toBeCloseTo(0, 6);
    expect(noseYaw.z).toBeCloseTo(0, 6);

    // 抬头 30° -> 机头应抬起 y = +sin(30°) = 0.5
    const qPitch = new Float64Array(4);
    quatFromEulerZYX(qPitch, 0, Math.PI / 6, 0, 0);
    const tqPitch = nedQuatToThree(qPitch[0]!, qPitch[1]!, qPitch[2]!, qPitch[3]!, new THREE.Quaternion());
    const nosePitch = new THREE.Vector3(0, 0, -1).applyQuaternion(tqPitch);
    expect(nosePitch.y).toBeCloseTo(0.5, 6);
    expect(nosePitch.z).toBeCloseTo(-Math.cos(Math.PI / 6), 6);

    // 右滚 30° -> 右翼 (+X) 应下压 y = -0.5
    const qRoll = new Float64Array(4);
    quatFromEulerZYX(qRoll, Math.PI / 6, 0, 0, 0);
    const tqRoll = nedQuatToThree(qRoll[0]!, qRoll[1]!, qRoll[2]!, qRoll[3]!, new THREE.Quaternion());
    const rightWing = new THREE.Vector3(1, 0, 0).applyQuaternion(tqRoll);
    expect(rightWing.y).toBeCloseTo(-0.5, 6);
    expect(rightWing.x).toBeCloseTo(Math.cos(Math.PI / 6), 6);
  });
});
