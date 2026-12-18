import { describe, expect, it, vi } from 'vitest';
import {
  BoxGeometry,
  Group,
  InstancedMesh,
  Mesh,
  MeshBasicMaterial
} from 'three';
import { buildWorldForScenario } from '../src/scenarios/assetCatalog.js';
import { compileSandboxedFcs } from '../src/worker/fcsSandbox.js';
import { FCS_TEMPLATES } from '../src/worker/fcsTemplates.js';
import {
  TELEMETRY_FRAME_BYTES,
  TF_F_ALPHA,
  TF_F_FIDELITY,
  TF_F_NZ,
  TF_SEQ,
  TF_TIME_SEC,
  type MainToWorkerMessage,
  type WorkerToMainMessage
} from '../src/worker/simProtocol.js';
import { SimClient, type WorkerLike } from '../src/worker/simClient.js';
import {
  computeFpmScreenOffset,
  computeTvcIndicatorState
} from '../src/hud/HudCanvas.js';
import {
  OSC_RING_CAPACITY,
  OscilloscopeBuffer
} from '../src/hud/OscilloscopeCanvas.js';
import { disposeObjectTree } from '../src/render/FlightScene.js';

describe('Web Audit Regressions: HUD Signs, Sandbox Hardening, Session Isolation, Oscilloscope & WebGL Disposal', () => {
  it('1. HUD TVC indicator sign convention is unified across F-16, HARV & Su-35 and FPM matches horizon scale 1:1', () => {
    // 抬头指令（三机型均为俯仰喷口负偏 -> +My 机头抬头 -> 屏幕向上 dotY < 0）
    const f16PitchUp = computeTvcIndicatorState('f16', 2, -10, 0, 0, 0);
    const harvPitchUp = computeTvcIndicatorState('fa18_harv', 4, -10, 0, -10, 0);
    const su35PitchUp = computeTvcIndicatorState('su35', 2, -10, -10, 0, 0);
    expect(f16PitchUp.dotY).toBeLessThan(0);
    expect(harvPitchUp.dotY).toBeLessThan(0);
    expect(su35PitchUp.dotY).toBeLessThan(0);

    // 机头右偏（+Mz）：F-16/HARV 为 yaw 轴负偏（喷口向左偏）；Su-35 为左正右负差动（n0 > 0, n1 < 0）
    const f16YawRight = computeTvcIndicatorState('f16', 2, 0, -10, 0, 0);
    const harvYawRight = computeTvcIndicatorState('fa18_harv', 4, 0, -10, 0, -10);
    const su35YawRight = computeTvcIndicatorState('su35', 2, +10, -10, 0, 0);
    expect(f16YawRight.dotX).toBeGreaterThan(0);
    expect(harvYawRight.dotX).toBeGreaterThan(0);
    expect(su35YawRight.dotX).toBeGreaterThan(0);

    // FPM 与人工地平线严格 1.0x pxPerDeg 共尺：平飞时 theta == alpha -> FPM 精确落在地平线上
    const pxPerDeg = 12;
    const fpm = computeFpmScreenOffset(6.5, -2.0, pxPerDeg, 180);
    expect(fpm.dy).toBeCloseTo(6.5 * pxPerDeg, 10);
    expect(fpm.dx).toBeCloseTo(-2.0 * pxPerDeg, 10);
  });

  it('2. fcsSandbox blocks prototype/eval escape patterns, survives out.nozzleCmdsRad corruption, and tvc_boost only boosts pitch axes', () => {
    // (a) 拒绝原型链逃逸、eval 与动态 import()
    const escapeSamples = [
      'function stepFcs(s, b, out) { ({}).constructor.constructor("return 1")(); }',
      'function stepFcs(s, b, out) { const x = out.__proto__; }',
      'function stepFcs(s, b, out) { eval("1+1"); }',
      'function stepFcs(s, b, out) { import("./simWorker.js"); }'
    ];
    for (const src of escapeSamples) {
      const res = compileSandboxedFcs(src);
      expect(res.ok).toBe(false);
      expect(res.error).toContain('沙盒安全限制');
    }

    // (b) 用户脚本恶意将 out.nozzleCmdsRad 置 null 不得导致 Worker/仿真核崩溃，且下一拍自动恢复有效引用
    const f16 = buildWorldForScenario('f16_combat_cruise', { enableDryden: false });
    const nullCorruptor = compileSandboxedFcs(
      `function stepFcs(s: SandboxFcsState, b: SandboxFcsOutput, out: SandboxFcsOutput) {
        (out as any).nozzleCmdsRad = null;
      }`
    );
    expect(nullCorruptor.ok).toBe(true);
    f16.world.setFighterFcsOverride(f16.meta.fighterId, nullCorruptor.hook!);
    expect(() => f16.world.advanceSeconds(0.05)).not.toThrow();
    const f16After = f16.world.getFighterRuntimeView(f16.meta.fighterId);
    expect(Number.isFinite(f16After.nozzleDeflectionsRad[0]!)).toBe(true);

    // (c) 回写阶段读取异常（恶意 getter 抛错）必须被 try/catch 捕获并触发安全回退回调
    const onRuntimeErr = vi.fn();
    const getterBomb = compileSandboxedFcs(
      `function stepFcs(s: SandboxFcsState, b: SandboxFcsOutput, out: SandboxFcsOutput) {
        Object.defineProperty(out, 'nozzleCmdsRad', {
          configurable: true,
          get() { throw new Error('readback bomb'); }
        });
      }`,
      onRuntimeErr
    );
    expect(getterBomb.ok).toBe(true);
    f16.world.setFighterFcsOverride(f16.meta.fighterId, getterBomb.hook!);
    expect(() => f16.world.advanceSeconds(0.05)).not.toThrow();
    expect(onRuntimeErr).toHaveBeenCalledTimes(1);

    // (d) tvc_boost 模板仅增强俯仰轴，严禁污染 F-16/HARV 的偏航喷口轴（轴 1 / 轴 3）
    const boostTemplate = FCS_TEMPLATES.find((t) => t.id === 'tvc_boost')!;
    const compiledBoost = compileSandboxedFcs(boostTemplate.code);
    expect(compiledBoost.ok).toBe(true);

    const harv = buildWorldForScenario('fa18_harv_poststall', { enableDryden: false });
    harv.world.setFighterPilotCommand(harv.meta.fighterId, {
      mode: 'post_stall',
      pitchStick: 0.9,
      rollStick: 0,
      yawPedal: 0,
      throttle: 1.0
    });
    harv.world.setFighterFcsOverride(harv.meta.fighterId, compiledBoost.hook!);
    harv.world.advanceSeconds(0.15);
    const harvView = harv.world.getFighterRuntimeView(harv.meta.fighterId);
    // 俯仰轴 0/2 应大幅负偏抬头，偏航轴 1/3 在纯拉杆时应保持接近 0（无偏航污染）
    expect(harvView.nozzleDeflectionsRad[0]!).toBeLessThan(-0.08);
    expect(harvView.nozzleDeflectionsRad[2]!).toBeLessThan(-0.08);
    expect(Math.abs(harvView.nozzleDeflectionsRad[1]!)).toBeLessThan(0.015);
    expect(Math.abs(harvView.nozzleDeflectionsRad[3]!)).toBeLessThan(0.015);
  });

  it('3. SimClient isolates stale cross-scenario messages by sessionId and recovers from hung replacement worker boot timeout', async () => {
    interface MockWorkerRecord {
      id: number;
      terminated: boolean;
      recycledCount: number;
      emit: (msg: WorkerToMainMessage) => void;
    }

    const records: MockWorkerRecord[] = [];
    let workerIdSeq = 0;

    const workerFactory = (): WorkerLike => {
      const id = ++workerIdSeq;
      const rec: MockWorkerRecord = {
        id,
        terminated: false,
        recycledCount: 0,
        emit: () => {}
      };
      records.push(rec);

      const mock: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: MainToWorkerMessage) {
          if (msg.type === 'recycleBuffer') {
            rec.recycledCount++;
            return;
          }
          if (msg.type === 'ping') {
            mock.onmessage?.({
              data: { type: 'pong', id: msg.id, sentAtMs: msg.sentAtMs, workerTimeMs: 0 }
            });
            return;
          }
          if (msg.type === 'init') {
            const built = buildWorldForScenario(msg.scenarioId, { enableDryden: false });
            mock.onmessage?.({
              data: {
                type: 'ready',
                sessionId: msg.sessionId,
                scenarioId: msg.scenarioId,
                restoredFromSnapshot: Boolean(msg.snapshot || msg.snapshotJson),
                restoredSimTimeSec: 0,
                meta: built.meta
              }
            });
          }
        },
        terminate() {
          rec.terminated = true;
        }
      };
      rec.emit = (m) => mock.onmessage?.({ data: m });
      return mock;
    };

    const receivedSeqs: number[] = [];
    const client = new SimClient({
      workerFactory,
      pingIntervalMs: 30,
      watchdogTimeoutMs: 90,
      bindVisibilityListener: false,
      callbacks: {
        onTelemetry: (f) => receivedSeqs.push(f[TF_SEQ]!)
      }
    });

    client.startScenario({ scenarioId: 'f16_combat_cruise' });
    // 切换一次场景使 sessionId 递增至 2（在同一 Worker 上发新 init）
    client.startScenario({ scenarioId: 'su35_canted_tvc' });

    // (a) 模拟 sessionId = 1 的陈旧在途遥测帧到达 -> 必须被丢弃且 ArrayBuffer 被零拷贝回收
    const staleBuf = new ArrayBuffer(TELEMETRY_FRAME_BYTES);
    new Float64Array(staleBuf)[TF_SEQ] = 999;
    records[0]!.emit({ type: 'telemetry', sessionId: 1, buffer: staleBuf });
    expect(receivedSeqs).not.toContain(999);
    expect(records[0]!.recycledCount).toBe(1);

    // 正常当前 sessionId = 2 的遥测帧被接收
    const freshBuf = new ArrayBuffer(TELEMETRY_FRAME_BYTES);
    new Float64Array(freshBuf)[TF_SEQ] = 42;
    records[0]!.emit({ type: 'telemetry', sessionId: 2, buffer: freshBuf });
    expect(receivedSeqs).toContain(42);
    client.dispose();

    // (b) 独立验证重建期启动超时防死锁（Worker #1 心跳卡死 -> 拉起 Worker #2 挂死不回 ready -> 超时二次拉起 Worker #3 恢复）
    const bootRecords: MockWorkerRecord[] = [];
    let bootSeq = 0;
    let freezeFirstWorker = false;
    const bootClient = new SimClient({
      workerFactory: (): WorkerLike => {
        const wid = ++bootSeq;
        const r: MockWorkerRecord = { id: wid, terminated: false, recycledCount: 0, emit: () => {} };
        bootRecords.push(r);
        const w: WorkerLike = {
          onmessage: null,
          onerror: null,
          postMessage(msg: MainToWorkerMessage) {
            if (msg.type === 'ping') {
              if (wid === 1 && freezeFirstWorker) return;
              if (wid === 2) return;
              w.onmessage?.({
                data: { type: 'pong', id: msg.id, sentAtMs: msg.sentAtMs, workerTimeMs: 0 }
              });
              return;
            }
            if (msg.type === 'init') {
              if (wid === 2) return; // 故意挂死在启动阶段，不发 ready
              const built = buildWorldForScenario(msg.scenarioId, { enableDryden: false });
              w.onmessage?.({
                data: {
                  type: 'ready',
                  sessionId: msg.sessionId,
                  scenarioId: msg.scenarioId,
                  restoredFromSnapshot: Boolean(msg.snapshot || msg.snapshotJson),
                  restoredSimTimeSec: 0,
                  meta: built.meta
                }
              });
            }
          },
          terminate() {
            r.terminated = true;
          }
        };
        return w;
      },
      pingIntervalMs: 25,
      watchdogTimeoutMs: 70,
      bindVisibilityListener: false
    });

    bootClient.startScenario({ scenarioId: 'f16_combat_cruise' });
    expect(bootRecords.length).toBe(1);
    freezeFirstWorker = true;

    // 等待 Worker #1 超时(>70ms) -> Worker #2 启动超时(>140ms) -> 自动杀掉并拉起 Worker #3 恢复
    await new Promise((res) => setTimeout(res, 420));
    expect(bootRecords.length).toBeGreaterThanOrEqual(3);
    expect(bootRecords[0]!.terminated).toBe(true);
    expect(bootRecords[1]!.terminated).toBe(true);
    expect(bootRecords[2]!.terminated).toBe(false);
    expect(bootClient.getWatchdogRecoveryCount()).toBeGreaterThanOrEqual(1);
    bootClient.dispose();
  });

  it('4. OscilloscopeBuffer persists across ring wraparound, deduplicates identical timestamps, and clears on time rewind', () => {
    const osc = new OscilloscopeBuffer();
    const frame = new Float64Array(128);

    // 推入超过环形容量（300）的采样点
    for (let i = 0; i < OSC_RING_CAPACITY + 45; i++) {
      frame[TF_TIME_SEC] = i * (1 / 60);
      frame[TF_F_ALPHA] = 0.1 + i * 0.0001;
      frame[TF_F_NZ] = 1.0;
      frame[TF_F_FIDELITY] = 0;
      osc.pushFrame(frame);
    }
    expect(osc.getSampleCount()).toBe(OSC_RING_CAPACITY);
    const vBeforeDup = osc.version;

    // 相同时间戳重复帧被去重（不推进环形头）
    osc.pushFrame(frame);
    expect(osc.version).toBe(vBeforeDup);

    // 时间回退超过 0.5s（如切场景或重置）自动清空重计
    frame[TF_TIME_SEC] = 0.02;
    osc.pushFrame(frame);
    expect(osc.getSampleCount()).toBe(1);
  });

  it('5. FlightScene.disposeObjectTree deduplicates and disposes geometries and materials across Mesh & InstancedMesh trees', () => {
    const root = new Group();
    const sharedGeo = new BoxGeometry(1, 1, 1);
    const uniqueGeo = new BoxGeometry(2, 2, 2);
    const sharedMat = new MeshBasicMaterial({ color: 0xffffff });
    const instMat = new MeshBasicMaterial({ color: 0x00ff00 });

    const geoSpyA = vi.spyOn(sharedGeo, 'dispose');
    const geoSpyB = vi.spyOn(uniqueGeo, 'dispose');
    const matSpyA = vi.spyOn(sharedMat, 'dispose');
    const matSpyB = vi.spyOn(instMat, 'dispose');

    root.add(new Mesh(sharedGeo, sharedMat));
    root.add(new Mesh(sharedGeo, [sharedMat, instMat]));
    root.add(new InstancedMesh(uniqueGeo, instMat, 12));

    const stats = disposeObjectTree(root);
    expect(stats.geometries).toBe(2);
    expect(stats.materials).toBe(2);
    expect(geoSpyA).toHaveBeenCalledTimes(1);
    expect(geoSpyB).toHaveBeenCalledTimes(1);
    expect(matSpyA).toHaveBeenCalledTimes(1);
    expect(matSpyB).toHaveBeenCalledTimes(1);
  });
});
