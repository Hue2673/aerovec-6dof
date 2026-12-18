import { describe, expect, it } from 'vitest';
import { AvionicsAudio } from '../src/audio/AvionicsAudio.js';
import { computeHudAdaptivePolicy } from '../src/hud/HudCanvas.js';
import {
  appendAndSyncAnchoredTrail,
  computeAdaptiveRenderScale,
  createAnchoredTrail
} from '../src/render/FlightScene.js';
import { buildWorldForScenario } from '../src/scenarios/assetCatalog.js';
import {
  FLIGHT_RECORDER_CAPACITY,
  FlightRecorder
} from '../src/tactical/FlightRecorder.js';
import { MissionDirector } from '../src/tactical/MissionDirector.js';
import {
  packTelemetryFrame,
  TELEMETRY_FRAME_FLOATS,
  TF_F_AB_MASK,
  TF_F_AGL,
  TF_F_AIRSPEED,
  TF_F_ALPHA,
  TF_F_MACH,
  TF_F_NZ,
  TF_F_VEL_D,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_CPA_REACHED,
  V_OFF_BEST_CPA,
  V_OFF_FLAGS
} from '../src/worker/simProtocol.js';

describe('Performance Architecture, Tactical Mission Director, Flight Recorder & Procedural Audio', () => {
  it('1. Sliding-window AnchoredTrail performs O(1) partial vertex uploads after ring saturation without per-frame full rebuilds', () => {
    const cap = 40;
    const trail = createAnchoredTrail(cap, 0xffffff, 0.8);
    // 推入 cap + 35 个采样点（远超容量但低于 2*cap 压缩阈值）
    for (let i = 0; i < cap + 35; i++) {
      const n = i * 25;
      appendAndSyncAnchoredTrail(trail, n, 0, -3000, 10, n, 0, -3000, true);
    }
    expect(trail.count).toBe(cap);
    expect(trail.partialUploadCount).toBe(cap + 35);
    expect(trail.fullUploadCount).toBe(0);

    // 继续推进跨过 2*cap 时仅发生 1 次整体压缩
    for (let i = cap + 35; i < cap * 2 + 2; i++) {
      const n = i * 25;
      appendAndSyncAnchoredTrail(trail, n, 0, -3000, 10, n, 0, -3000, true);
    }
    expect(trail.fullUploadCount).toBe(1);
    trail.line.geometry.dispose();
    (trail.line.material as { dispose: () => void }).dispose();
  });

  it('2. computeAdaptiveRenderScale steps down cleanly under 4x CPU throttle and recovers smoothly under headroom', () => {
    let scale = 1.0;
    // 严重负载 (>62ms) 快速降档并钳位于 minScale
    for (let i = 0; i < 6; i++) {
      scale = computeAdaptiveRenderScale(scale, 95, 0.52, 1.0);
    }
    expect(scale).toBe(0.52);

    // 舒适滞回区间 [21ms, 36ms] 保持稳定防抖动
    const held = computeAdaptiveRenderScale(scale, 28, 0.52, 1.0);
    expect(held).toBe(0.52);

    // 算力充裕 (<21ms) 平滑回升至 1.0
    for (let i = 0; i < 12; i++) {
      scale = computeAdaptiveRenderScale(scale, 16.6, 0.52, 1.0);
    }
    expect(scale).toBe(1.0);

    // 验证 HUD 自适应合成策略：60Hz 满帧零降频，4x 重度节流降频错峰与降像素
    const fastHud = computeHudAdaptivePolicy(16.7);
    expect(fastHud.minIntervalMs).toBe(0);
    expect(fastHud.pixelScale).toBe(1.0);

    const midHud = computeHudAdaptivePolicy(40);
    expect(midHud.minIntervalMs).toBeGreaterThan(0);
    expect(midHud.pixelScale).toBeLessThan(1.0);

    const heavyHud = computeHudAdaptivePolicy(140);
    expect(heavyHud.minIntervalMs).toBeGreaterThan(midHud.minIntervalMs);
    expect(heavyHud.pixelScale).toBeLessThanOrEqual(midHud.pixelScale);
  });

  it('3. MissionDirector computes DLZ/shootCue, Master Warnings, and grades live combat/maneuver missions accurately', () => {
    const built = buildWorldForScenario('f16_combat_cruise', { enableDryden: false });
    built.world.advanceSeconds(0.1);
    const frame = new Float64Array(TELEMETRY_FRAME_FLOATS);
    const fView = built.world.getFighterRuntimeView(built.meta.fighterId);
    packTelemetryFrame(
      frame,
      {
        seq: 1,
        timeSec: built.world.timeSec,
        simSpeedRatio: 1,
        paused: false,
        protectiveSlowMo: false,
        physMsPerSimSec: 20,
        customFcsActive: false,
        scenarioIndex: built.meta.scenarioIndex,
        wallTimeMs: 0,
        lastBatchTicks: 6,
        lastBatchMs: 0.4
      },
      fView,
      built.meta.vehicleIds.map((id) => built.world.getVehicleRuntimeView(id)),
      built.meta.targetIds.map((id) => built.world.getTargetRuntimeView(id))
    );

    const director = new MissionDirector('f16_combat_cruise');
    const st = director.update(frame, built.meta);
    expect(st.hasTarget).toBe(true);
    expect(st.targetRangeM).toBeGreaterThan(3000);
    expect(st.inRange).toBe(true);
    expect(st.shootCue).toBe(true);
    expect(st.warningLevel).toBe('none');

    // 模拟低空大下沉率触发 PULL UP 红警
    frame[TF_F_AGL] = 95;
    frame[TF_F_VEL_D] = 28; // VSI = -28 m/s
    director.update(frame, built.meta);
    expect(director.state.pullUp).toBe(true);
    expect(director.state.warningLevel).toBe('warning');
    expect(director.state.warningText).toBe('PULL UP');

    // 恢复高度并模拟 6.2m 实弹精确命中 -> S 级通关
    frame[TF_F_AGL] = 3000;
    frame[TF_F_VEL_D] = 0;
    frame[TF_VEHICLES_OFFSET + V_OFF_FLAGS] = V_FLAG_CPA_REACHED;
    frame[TF_VEHICLES_OFFSET + V_OFF_BEST_CPA] = 6.2;
    director.update(frame, built.meta);
    expect(director.state.missionCompleted).toBe(true);
    expect(director.state.missionGrade).toBe('S');

    // 验证 HARV 眼镜蛇大迎角突破与改出评分
    director.reset('fa18_harv_poststall');
    const harvFrame = new Float64Array(TELEMETRY_FRAME_FLOATS);
    harvFrame[TF_TIME_SEC] = 1.0;
    harvFrame[TF_F_ALPHA] = (72 * Math.PI) / 180;
    harvFrame[TF_F_AIRSPEED] = 85;
    director.update(harvFrame, { ...built.meta, scenarioId: 'fa18_harv_poststall' });
    expect(director.state.missionCompleted).toBe(false);

    harvFrame[TF_TIME_SEC] = 4.0;
    harvFrame[TF_F_ALPHA] = (12 * Math.PI) / 180;
    harvFrame[TF_F_AIRSPEED] = 92;
    director.update(harvFrame, { ...built.meta, scenarioId: 'fa18_harv_poststall' });
    expect(director.state.missionCompleted).toBe(true);
    expect(director.state.missionGrade).toBe('S');
  });

  it('4. FlightRecorder tracks 5Hz ring history, peak envelope, tactical events, and resets on time rewind', () => {
    const rec = new FlightRecorder();
    const frame = new Float64Array(TELEMETRY_FRAME_FLOATS);
    frame[TF_VEHICLE_COUNT] = 1;

    for (let i = 0; i < FLIGHT_RECORDER_CAPACITY + 25; i++) {
      frame[TF_TIME_SEC] = i * 0.25;
      frame[TF_F_MACH] = 0.6 + (i === 10 ? 0.85 : 0);
      frame[TF_F_NZ] = i === 12 ? 6.8 : 1.0;
      frame[TF_F_ALPHA] = ((i === 15 ? 62 : 5) * Math.PI) / 180;
      frame[TF_F_AB_MASK] = i >= 5 ? 1 : 0;
      if (i === 20) {
        frame[TF_VEHICLES_OFFSET + V_OFF_FLAGS] = V_FLAG_CPA_REACHED;
        frame[TF_VEHICLES_OFFSET + V_OFF_BEST_CPA] = 9.4;
      }
      rec.pushFrame(frame);
    }

    expect(rec.count).toBe(FLIGHT_RECORDER_CAPACITY);
    expect(rec.peaks.maxMach).toBeCloseTo(1.45, 2);
    expect(rec.peaks.maxNzG).toBeCloseTo(6.8, 2);
    expect(rec.peaks.maxAlphaDeg).toBeCloseTo(62, 1);
    expect(rec.peaks.minCpaM).toBeCloseTo(9.4, 2);
    expect(rec.events.some((e) => e.kind === 'AB')).toBe(true);
    expect(rec.events.some((e) => e.kind === 'CPA')).toBe(true);

    // 时间回退自动重置
    frame[TF_TIME_SEC] = 0.1;
    rec.pushFrame(frame);
    expect(rec.count).toBe(1);
  });

  it('5. AvionicsAudio degrades safely with zero exceptions in headless/Node environments without AudioContext', () => {
    const audio = new AvionicsAudio();
    expect(audio.isEnabled()).toBe(false);
    expect(() => audio.setEnabled(true)).not.toThrow();
    expect(audio.isEnabled()).toBe(false);
    const director = new MissionDirector('f16_combat_cruise');
    const frame = new Float64Array(TELEMETRY_FRAME_FLOATS);
    expect(() => audio.update(frame, director.state)).not.toThrow();
    expect(() => audio.playLaunchCue()).not.toThrow();
    expect(() => audio.dispose()).not.toThrow();
  });
});
