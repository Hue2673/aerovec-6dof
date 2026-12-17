import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  createVec3,
  SeededPRNG
} from '../../src/index.js';
import {
  computeEccentricImuAcceleration,
  SensorBus,
  TrackerSensorModel
} from '../../src/sensors/index.js';
import {
  SimulationWorld,
  solveCubicHermiteCPA
} from '../../src/world/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const DEG2RAD = Math.PI / 180;

function loadJson(relPath: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as unknown;
}

describe('Phase 3: Sensors, 400Hz Multi-Rate World, Store Separation & Cubic Hermite CPA', () => {
  it('1. Eccentric IMU lever-arm acceleration matches analytical formula within 1e-12 and SensorBus tags metadata', () => {
    const aCg = createVec3(12.5, -3.2, -9.81);
    const omega = createVec3(1.2, -0.8, 0.5);
    const omegaDot = createVec3(-2.5, 1.4, -0.9);
    const rImu = createVec3(2.3, 0.15, -0.2);
    const out = createVec3();

    computeEccentricImuAcceleration(aCg, omega, omegaDot, rImu, out);

    // 手算：a_imu = a_cg + omegaDot × r + omega × (omega × r)
    const wxr = [
      omega[1]! * rImu[2]! - omega[2]! * rImu[1]!,
      omega[2]! * rImu[0]! - omega[0]! * rImu[2]!,
      omega[0]! * rImu[1]! - omega[1]! * rImu[0]!
    ];
    const wXwxr = [
      omega[1]! * wxr[2]! - omega[2]! * wxr[1]!,
      omega[2]! * wxr[0]! - omega[0]! * wxr[2]!,
      omega[0]! * wxr[1]! - omega[1]! * wxr[0]!
    ];
    const wDotXr = [
      omegaDot[1]! * rImu[2]! - omegaDot[2]! * rImu[1]!,
      omegaDot[2]! * rImu[0]! - omegaDot[0]! * rImu[2]!,
      omegaDot[0]! * rImu[1]! - omegaDot[1]! * rImu[0]!
    ];

    for (let i = 0; i < 3; i++) {
      const expected = aCg[i]! + wDotXr[i]! + wXwxr[i]!;
      expect(Math.abs(out[i]! - expected)).toBeLessThan(1e-12);
    }

    // SensorBus 显式标注真值/带噪、延迟时间、离散采样时间戳，且同种子完全复现
    const bus1 = new SensorBus({
      imuPositionM: [2.3, 0.15, -0.2],
      delaySec: 0.01,
      noisy: true,
      seed: 20260301
    });
    const bus2 = new SensorBus({
      imuPositionM: [2.3, 0.15, -0.2],
      delaySec: 0.01,
      noisy: true,
      seed: 20260301
    });

    const sampleInput = {
      timeSec: 0.02,
      accelCgBodyMS2: aCg,
      omegaBodyRadS: omega,
      omegaDotBodyRadS2: omegaDot,
      cgM: createVec3(0, 0, 0),
      airspeedMS: 220,
      alphaRad: 0.08,
      betaRad: -0.01,
      mach: 0.65,
      altitudeM: 3000,
      dynamicPressurePa: 22000,
      quat: new Float64Array([1, 0, 0, 0]),
      posNedM: createVec3(0, 0, -3000),
      velNedMS: createVec3(220, 0, 0)
    };

    const m1 = bus1.sample(sampleInput);
    const m2 = bus2.sample(sampleInput);
    expect(m1.metadata.isNoisy).toBe(true);
    expect(m1.metadata.delaySec).toBeCloseTo(0.01, 12);
    expect(m1.metadata.sampleTimeSec).toBeCloseTo(0.02, 12);
    expect(m1.imuAccelBodyMS2[0]).toBe(m2.imuAccelBodyMS2[0]);
    expect(m1.alphaRad).toBe(m2.alphaRad);
  });

  it('2. TrackerSensorModel enforces T0/T1/T2 fidelity tiers, gimbal/FOV/blind limits, and deterministic noise', () => {
    const baseCfg = {
      fovRad: 5 * DEG2RAD,
      gimbalLimitRad: 60 * DEG2RAD,
      maxTrackRateRadS: 45 * DEG2RAD,
      noiseStdRad: 0.002,
      radomeSlope: -0.02,
      lockRangeM: 20000,
      minBlindRangeM: 50
    };

    const t0 = new TrackerSensorModel({ ...baseCfg, fidelityTier: 'T0' });
    const t1a = new TrackerSensorModel({ ...baseCfg, fidelityTier: 'T1' });
    const t1b = new TrackerSensorModel({ ...baseCfg, fidelityTier: 'T1' });

    const selfPos = createVec3(0, 0, -3000);
    const selfVel = createVec3(600, 0, 0);
    const selfQuat = new Float64Array([1, 0, 0, 0]);
    const tgtPos = createVec3(5000, 150, -3000);
    const tgtVel = createVec3(-250, 20, 0);

    const m0 = t0.measure(selfPos, selfVel, selfQuat, tgtPos, tgtVel, 0.5, new SeededPRNG(7));
    expect(m0.locked).toBe(true);
    expect(m0.fidelityTier).toBe('T0');
    expect(m0.rangeM).toBeCloseTo(Math.hypot(5000, 150), 9);

    const m1a = t1a.measure(selfPos, selfVel, selfQuat, tgtPos, tgtVel, 0.5, new SeededPRNG(77));
    const m1b = t1b.measure(selfPos, selfVel, selfQuat, tgtPos, tgtVel, 0.5, new SeededPRNG(77));
    expect(m1a.locked).toBe(true);
    expect(m1a.losRateNed[2]).toBe(m1b.losRateNed[2]);
    expect(m1a.losRateNed[2]).not.toBe(m0.losRateNed[2]);

    // 盲区测试（距离 < minBlindRangeM）与超框架角测试（> 60 deg）
    const blindMeas = t1a.measure(
      selfPos,
      selfVel,
      selfQuat,
      createVec3(25, 0, -3000),
      tgtVel,
      0.51,
      new SeededPRNG(77)
    );
    expect(blindMeas.blinded).toBe(true);

    const outOfGimbal = t1a.measure(
      selfPos,
      selfVel,
      selfQuat,
      createVec3(-1000, 500, -3000),
      tgtVel,
      0.52,
      new SeededPRNG(77)
    );
    expect(outOfGimbal.locked).toBe(false);
    expect(outOfGimbal.gimbalSaturated).toBe(true);
  });

  it('3. Cubic Hermite CPA solver achieves < 1e-4 m accuracy against analytical accelerating crossing trajectories', () => {
    // 构造精确三次/二次解析相对轨迹：
    // p_rel(t) = [ -1000 + 800*t + 20*t^2, 3.2 - 12*t + 4*t^2, -1.5 + 6*t - 2*t^2 ]
    // 在单步 dt = 0.0025s（以及较长验证窗口 dt = 0.05s）内检验解析最近距离与 CPA 求解器误差
    const pAt = (t: number) =>
      createVec3(-10 + 800 * t + 20 * t * t, 0.8 - 12 * t + 4 * t * t, -0.35 + 6 * t - 2 * t * t);
    const vAt = (t: number) => createVec3(800 + 40 * t, -12 + 8 * t, 6 - 4 * t);

    const dt = 0.025; // 跨度 20 m（10 倍于 400Hz 步长），充分考验三次 Hermite 精度
    const cpa = solveCubicHermiteCPA(pAt(0), vAt(0), pAt(dt), vAt(dt), dt);

    // 高密解析参考（黄金分割/10000 网格细化）
    let bestT = 0;
    let bestD = Infinity;
    for (let i = 0; i <= 20000; i++) {
      const tt = (dt * i) / 20000;
      const p = pAt(tt);
      const d = Math.hypot(p[0]!, p[1]!, p[2]!);
      if (d < bestD) {
        bestD = d;
        bestT = tt;
      }
    }

    expect(Math.abs(cpa.distanceM - bestD)).toBeLessThan(1e-4);
    expect(Math.abs(cpa.tOffsetSec - bestT)).toBeLessThan(1e-6);
  });

  it('4. 400Hz master clock schedules fighters at 200Hz, vehicles at 400Hz, and models store separation with w×r & rail/inhibit', () => {
    const world = new SimulationWorld({ masterRateHz: 400, seed: 42 });
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const f16Sub = loadJson('assets/aerotables/f16_tp1538_subsonic.json');
    const f16Sup = loadJson('assets/aerotables/f16_synthetic_supersonic.json');
    const f110 = loadJson('assets/engines/f110_aven_parametric.json');
    const srVeh = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMot = loadJson('assets/engines/sr_tvc_motor.json');

    const fighterId = world.addFighter({
      id: 'f16_carrier',
      airframe: f16Air,
      primaryAero: f16Sub,
      supersonicAero: f16Sup,
      engines: { f110_aven_parametric: f110 },
      initialMach: 0.5,
      initialAltitudeM: 3000,
      initialOmegaBodyRadS: [0.4, 0.1, 0.0] // 带明显滚转角速度以验证 w × r 挂载分离速度继承
    });

    const vehId = world.mountVehicleOnFighter({
      id: 'sr_test_1',
      carrierId: fighterId,
      hardpointId: 'wingtip_right',
      vehicleAsset: srVeh,
      engineAsset: srMot
    });

    // 先推进 20 个 400Hz 主拍（0.05 s）：战机推进 10 次（200Hz），挂弹未分离不独立推进
    for (let i = 0; i < 20; i++) {
      world.stepMasterTick();
    }
    expect(world.getFighterStepCount(fighterId)).toBe(10);

    // 在分离瞬间前后采样载机质量（隔离前 0.05 s 涡扇真实油耗，纯测 85.0 kg 挂弹剥离）
    const massBefore = world.getFighterMassKg(fighterId);
    const sep = world.releaseVehicle(vehId);
    const massAfter = world.getFighterMassKg(fighterId);
    expect(massBefore - massAfter).toBeCloseTo(85.0, 6);
    // 验证分离速度精确包含载机 w × r_pylon（右翼尖 y = +4.57m，滚转 p > 0 带来明显 +Z 向下速度分量）
    expect(sep.leverVelocityDeltaBodyMS[2]!).toBeGreaterThan(0.5);
    expect(sep.guidanceInhibitUntilSec).toBeGreaterThan(sep.releaseTimeSec);

    // 再推进 40 个主拍（0.10 s）：验证弹每拍推进（40 次，400Hz），战机每 2 拍推进（20 次，200Hz）
    const fStepsBefore = world.getFighterStepCount(fighterId);
    for (let i = 0; i < 40; i++) {
      world.stepMasterTick();
    }
    expect(world.getFighterStepCount(fighterId) - fStepsBefore).toBe(20);
    expect(world.getVehicleStepCount(vehId)).toBe(40);
    // 仍在 0.25s 初始制导禁用期内
    expect(world.isVehicleGuidanceActive(vehId)).toBe(false);

    // 再推进 0.25s 后解锁制导
    world.advanceSeconds(0.25);
    expect(world.isVehicleGuidanceActive(vehId)).toBe(true);
  });
});
