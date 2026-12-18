import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  airframeAssetSchema,
  buildAirframeTurbofanUnits,
  createVec3,
  SeededPRNG
} from '../../src/index.js';
import { FighterTvcFcs, type FighterFcsStepInput } from '../../src/fcs/index.js';
import { SensorBus } from '../../src/sensors/index.js';
import {
  SimulationWorld,
  solveCubicHermiteCPA,
  type SimulationWorldSnapshot
} from '../../src/world/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');

function loadJson(relPath: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as unknown;
}

function buildF16World(options?: {
  initialAltitudeM?: number;
  initialMach?: number;
  initialThrottle?: number;
  autoTrim?: boolean;
  initialGearDeployed?: boolean;
  mountMissiles?: boolean;
  seed?: number;
}) {
  const world = new SimulationWorld({
    masterRateHz: 400,
    seed: options?.seed ?? 202612
  });
  const airframeRaw = loadJson('assets/airframes/f16_baseline.json');
  const airframe = airframeAssetSchema.parse(airframeRaw);

  const fighterId = world.addFighter({
    id: 'f16',
    airframe: airframeRaw,
    primaryAero: loadJson('assets/aerotables/f16_tp1538_subsonic.json'),
    supersonicAero: loadJson('assets/aerotables/f16_synthetic_supersonic.json'),
    engines: { f110_aven_parametric: loadJson('assets/engines/f110_aven_parametric.json') },
    initialMach: options?.initialMach ?? 0.5,
    initialAltitudeM: options?.initialAltitudeM ?? 3000,
    initialThrottle: options?.initialThrottle,
    initialGearDeployed: options?.initialGearDeployed ?? false,
    autoTrim: options?.autoTrim ?? true,
    enableFcs: true
  });

  const vehicleIds: string[] = [];
  if (options?.mountMissiles) {
    const tgtId = world.addTarget({
      id: 'tgt',
      initialPosNedM: [4200, 120, -3000],
      initialVelNedMS: [180, 0, 0]
    });
    const hpId = airframe.hardpoints[0]!.id;
    const m1 = world.mountVehicleOnFighter({
      id: 'msl_1',
      carrierId: fighterId,
      hardpointId: hpId,
      vehicleAsset: loadJson('assets/vehicles/generic_sr_tvc_vehicle.json'),
      engineAsset: loadJson('assets/engines/sr_tvc_motor.json'),
      targetId: tgtId,
      guidanceMode: 'apn'
    });
    vehicleIds.push(m1);
  }
  return { world, fighterId, vehicleIds };
}

describe('Phase 3 Audit Regressions & Property Invariants', () => {
  it('1. [Property] HermiteCPA exact monotone fast-path agrees with dense 400-sample reference across 500 random trajectories', () => {
    const prng = new SeededPRNG(20260417);
    const p0 = createVec3();
    const v0 = createVec3();
    const p1 = createVec3();
    const v1 = createVec3();

    let checked = 0;
    let interiorMinimaCount = 0;

    for (let trial = 0; trial < 500; trial++) {
      // 混合远场高速收敛、近场掠过、同向分离与大曲率轨迹，覆盖快路径与全求解路径
      const nearField = trial % 3 === 0;
      const dt = nearField ? 0.0025 + prng.nextUniform() * 0.04 : 0.0025;
      const posScale = nearField ? 12 : 4000;
      const velScale = nearField ? 600 : 800;

      for (let i = 0; i < 3; i++) {
        p0[i] = (prng.nextUniform() * 2 - 1) * posScale;
        v0[i] = (prng.nextUniform() * 2 - 1) * velScale;
        const accel = (prng.nextUniform() * 2 - 1) * 180;
        v1[i] = v0[i]! + accel * dt;
        p1[i] =
          p0[i]! +
          0.5 * (v0[i]! + v1[i]!) * dt +
          (prng.nextUniform() * 2 - 1) * (nearField ? 0.2 : 0.05);
      }

      const res = solveCubicHermiteCPA(p0, v0, p1, v1, dt);

      // 构造同参数三次 Hermite 曲线并用 400 等分网格验证全局上界与端点约束
      const c0x = p0[0]!;
      const c0y = p0[1]!;
      const c0z = p0[2]!;
      const c1x = v0[0]! * dt;
      const c1y = v0[1]! * dt;
      const c1z = v0[2]! * dt;
      const c2x = 3 * (p1[0]! - p0[0]!) - (2 * v0[0]! + v1[0]!) * dt;
      const c2y = 3 * (p1[1]! - p0[1]!) - (2 * v0[1]! + v1[1]!) * dt;
      const c2z = 3 * (p1[2]! - p0[2]!) - (2 * v0[2]! + v1[2]!) * dt;
      const c3x = 2 * (p0[0]! - p1[0]!) + (v0[0]! + v1[0]!) * dt;
      const c3y = 2 * (p0[1]! - p1[1]!) + (v0[1]! + v1[1]!) * dt;
      const c3z = 2 * (p0[2]! - p1[2]!) + (v0[2]! + v1[2]!) * dt;

      let refMinDist = Number.POSITIVE_INFINITY;
      for (let k = 0; k <= 400; k++) {
        const s = k / 400;
        const px = c0x + s * (c1x + s * (c2x + s * c3x));
        const py = c0y + s * (c1y + s * (c2y + s * c3y));
        const pz = c0z + s * (c1z + s * (c2z + s * c3z));
        const d = Math.hypot(px, py, pz);
        if (d < refMinDist) refMinDist = d;
      }

      expect(res.tOffsetSec).toBeGreaterThanOrEqual(0);
      expect(res.tOffsetSec).toBeLessThanOrEqual(dt + 1e-15);
      // 求解器结果不能劣于 400 采样点网格最小值（允许微小浮点舍入容差）
      expect(res.distanceM).toBeLessThanOrEqual(refMinDist + 1e-9);
      if (res.tOffsetSec > 1e-6 * dt && res.tOffsetSec < (1 - 1e-6) * dt) {
        interiorMinimaCount++;
      }
      checked++;
    }

    expect(checked).toBe(500);
    expect(interiorMinimaCount).toBeGreaterThan(20);
  });

  it('2. FighterTvcFcs precomputed unit-thrust Jacobian matches moment direction and handles zero-thrust safely on F-16, HARV & Su-35', () => {
    const specs = [
      {
        name: 'f16',
        airframe: loadJson('assets/airframes/f16_baseline.json'),
        engines: { f110_aven_parametric: loadJson('assets/engines/f110_aven_parametric.json') },
        expectedAxes: 2
      },
      {
        name: 'harv',
        airframe: loadJson('assets/airframes/fa18_harv_tvc.json'),
        engines: { f404_harv_vanes: loadJson('assets/engines/f404_harv_vanes.json') },
        expectedAxes: 4
      },
      {
        name: 'su35',
        airframe: loadJson('assets/airframes/su35_illustrative.json'),
        engines: { al41f1s_canted: loadJson('assets/engines/al41f1s_canted.json') },
        expectedAxes: 2
      }
    ];

    for (const spec of specs) {
      const airframe = airframeAssetSchema.parse(spec.airframe);
      const engineUnits = buildAirframeTurbofanUnits(airframe, spec.engines);
      const fcs = new FighterTvcFcs(airframe, engineUnits);
      const numEngines = engineUnits.length;

      // (a) 正向大推力 + post_stall 满拉抬头 -> 俯仰喷口必须向负方向偏转以产生抬头 +My 力矩
      const thrusts = new Float64Array(numEngines).fill(95_000);
      const baseInput: FighterFcsStepInput = {
        dtSec: 0.01,
        pilot: { mode: 'post_stall', pitchStick: 1.0, rollStick: 0, yawPedal: 0, throttle: 1.0 },
        airspeedMS: 95,
        alphaRad: 0.35,
        betaRad: 0,
        mach: 0.28,
        dynamicPressurePa: 4200,
        nzG: 1.2,
        omegaBodyRadS: createVec3(0, 0, 0),
        quat: new Float64Array([1, 0, 0, 0]),
        cgM: createVec3(0, 0, 0),
        inertiaDiagKgM2: createVec3(12000, 75000, 85000),
        engineGrossThrustsN: thrusts
      };

      const out = fcs.step(baseInput);
      let axisCount = 0;
      for (const arr of out.nozzleAngleCmdsRad) {
        for (let k = 0; k < arr.length; k++) {
          expect(Number.isFinite(arr[k]!)).toBe(true);
          axisCount++;
        }
      }
      expect(axisCount).toBe(spec.expectedAxes);
      // 喷口 0 在三机型上均参与俯仰控制，满拉抬头指令应输出负偏角（射流向下 -> 机尾下压 -> 抬头 +My）
      expect(out.nozzleAngleCmdsRad[0]![0]!).toBeLessThan(-0.01);

      // (b) 零推力熄火边界 -> 所有喷口指令必须安全归零且无 NaN/Infinity
      const zeroOut = fcs.step({
        ...baseInput,
        engineGrossThrustsN: new Float64Array(numEngines).fill(0)
      });
      for (const arr of zeroOut.nozzleAngleCmdsRad) {
        for (let k = 0; k < arr.length; k++) {
          expect(arr[k]).toBe(0);
        }
      }
    }
  });

  it('3. SimulationWorld.importSnapshot() pre-validates atomically and immediately refreshes runway gear contacts & aero ledger', () => {
    const { world, fighterId } = buildF16World({
      initialAltitudeM: 1.92,
      initialMach: 0.0,
      initialThrottle: 0.0,
      autoTrim: false,
      initialGearDeployed: true
    });
    world.setFighterGearControl(fighterId, {
      deployed: true,
      noseSteerCmd: 0,
      leftBrakeCmd: 0.1,
      rightBrakeCmd: 0.1
    });
    world.advanceSeconds(0.35);

    const beforeView = world.getFighterRuntimeView(fighterId);
    expect(beforeView.gearContactCount).toBeGreaterThan(0);
    const validSnap = world.exportSnapshot();
    const savedTime = world.timeSec;
    const savedAlt = beforeView.altitudeM;

    // (a) 畸形快照必须原子拒绝：抛错且不得污染现有世界状态
    const malformedSnap: SimulationWorldSnapshot = {
      ...validSnap,
      fighters: validSnap.fighters.map((f) => ({
        ...f,
        state: [1, 2, 3] // 故意截断 13 维状态矢量
      }))
    };
    expect(() => world.importSnapshot(malformedSnap)).toThrow();
    expect(world.timeSec).toBe(savedTime);
    expect(world.getFighterRuntimeView(fighterId).altitudeM).toBe(savedAlt);
    expect(world.getFighterRuntimeView(fighterId).gearContactCount).toBe(beforeView.gearContactCount);

    // (b) 全新世界直接 importSnapshot 后无需步进，起落架接地数与气动账本必须立即有效
    const { world: freshWorld } = buildF16World({
      initialAltitudeM: 1.92,
      initialMach: 0.0,
      initialThrottle: 0.0,
      autoTrim: false,
      initialGearDeployed: true
    });
    freshWorld.importSnapshot(validSnap);
    const restoredView = freshWorld.getFighterRuntimeView(fighterId);
    expect(restoredView.gearContactCount).toBe(beforeView.gearContactCount);
    expect(restoredView.ledger.tableWeight).toBeCloseTo(beforeView.ledger.tableWeight, 12);
    expect(restoredView.activeFidelity).toBe(beforeView.activeFidelity);

    // 紧接着同步推进 0.1s 必须与原世界按位一致
    world.advanceSeconds(0.1);
    freshWorld.advanceSeconds(0.1);
    const afterA = world.getFighterRuntimeView(fighterId);
    const afterB = freshWorld.getFighterRuntimeView(fighterId);
    expect(afterB.altitudeM).toBe(afterA.altitudeM);
    expect(afterB.airspeedMS).toBe(afterA.airspeedMS);
    expect(afterB.alphaRad).toBe(afterA.alphaRad);
  });

  it('4. SensorBus exports compact 1-slot snapshots when delaySec === 0 and preserves bit-exact delayed noisy round-trip', () => {
    const sampleIn = {
      timeSec: 0,
      accelCgBodyMS2: createVec3(2.1, -0.4, -9.81),
      omegaBodyRadS: createVec3(0.3, -0.2, 0.1),
      omegaDotBodyRadS2: createVec3(-0.5, 0.4, -0.2),
      cgM: createVec3(0.05, 0, -0.02),
      airspeedMS: 185,
      alphaRad: 0.09,
      betaRad: -0.01,
      mach: 0.56,
      altitudeM: 3200,
      dynamicPressurePa: 15200,
      quat: new Float64Array([1, 0, 0, 0]),
      posNedM: createVec3(120, -40, -3200),
      velNedMS: createVec3(185, 0, 0)
    };

    // (a) delaySec === 0 紧凑快照仅导出 1 个槽位，显著缩小快照 JSON 体积
    const zeroDelay = new SensorBus({
      imuPositionM: [2.1, 0, -0.1],
      delaySec: 0,
      noisy: false
    });
    for (let i = 1; i <= 40; i++) {
      zeroDelay.sample({ ...sampleIn, timeSec: i * 0.0025 });
    }
    const compactSnap = zeroDelay.exportSnapshot();
    expect(compactSnap.ring.length).toBe(1);
    expect(compactSnap.ringCount).toBe(1);

    const zeroDelayRestored = new SensorBus({
      imuPositionM: [2.1, 0, -0.1],
      delaySec: 0,
      noisy: false
    });
    zeroDelayRestored.importSnapshot(compactSnap);
    const nextA = zeroDelay.sample({ ...sampleIn, timeSec: 41 * 0.0025 });
    const nextB = zeroDelayRestored.sample({ ...sampleIn, timeSec: 41 * 0.0025 });
    expect(nextB.imuNzG).toBe(nextA.imuNzG);
    expect(nextB.alphaRad).toBe(nextA.alphaRad);

    // (b) delaySec > 0 且开启噪声 -> 经 JSON 往返后后续输出必须按位严格一致
    const delayed = new SensorBus({
      imuPositionM: [2.1, 0, -0.1],
      delaySec: 0.015,
      noisy: true,
      seed: 98765
    });
    for (let i = 1; i <= 12; i++) {
      delayed.sample({ ...sampleIn, timeSec: i * 0.0025, airspeedMS: 185 + i * 0.1 });
    }
    const delayedSnap = JSON.parse(JSON.stringify(delayed.exportSnapshot()));
    expect(delayedSnap.ring.length).toBe(12); // 未满 32 槽时仅导出实际有效槽位数

    const delayedRestored = new SensorBus({
      imuPositionM: [2.1, 0, -0.1],
      delaySec: 0.015,
      noisy: true,
      seed: 1
    });
    delayedRestored.importSnapshot(delayedSnap);

    for (let i = 13; i <= 25; i++) {
      const sA = delayed.sample({ ...sampleIn, timeSec: i * 0.0025, airspeedMS: 185 + i * 0.1 });
      const sB = delayedRestored.sample({ ...sampleIn, timeSec: i * 0.0025, airspeedMS: 185 + i * 0.1 });
      expect(sB.imuNzG).toBe(sA.imuNzG);
      expect(sB.alphaRad).toBe(sA.alphaRad);
      expect(sB.airspeedMS).toBe(sA.airspeedMS);
      expect(sB.metadata.sampleTimeSec).toBe(sA.metadata.sampleTimeSec);
    }
  });

  it('5. [Invariant] SimulationWorld lazy telemetry & RK4 k1 cache preserve strict observer invariance (polling every tick vs quiet stepping)', () => {
    const quiet = buildF16World({ mountMissiles: true, seed: 4242 });
    const observed = buildF16World({ mountMissiles: true, seed: 4242 });

    quiet.world.releaseVehicle(quiet.vehicleIds[0]!);
    observed.world.releaseVehicle(observed.vehicleIds[0]!);

    // 静默连续推演 400 步 vs 每 3 步读取战机与导弹 RuntimeView（强制交替触发 telemetryDirty 刷新）
    for (let tick = 0; tick < 400; tick++) {
      quiet.world.stepMasterTick();
      observed.world.stepMasterTick();
      if (tick % 3 === 0) {
        observed.world.getFighterRuntimeView(observed.fighterId);
        observed.world.getVehicleRuntimeView(observed.vehicleIds[0]!);
      }
    }

    const qF = quiet.world.getFighterRuntimeView(quiet.fighterId);
    const oF = observed.world.getFighterRuntimeView(observed.fighterId);
    const qV = quiet.world.getVehicleRuntimeView(quiet.vehicleIds[0]!);
    const oV = observed.world.getVehicleRuntimeView(observed.vehicleIds[0]!);

    expect(oF.altitudeM).toBe(qF.altitudeM);
    expect(oF.airspeedMS).toBe(qF.airspeedMS);
    expect(oF.alphaRad).toBe(qF.alphaRad);
    expect(oF.nzG).toBe(qF.nzG);
    expect(oV.posNedM[0]).toBe(qV.posNedM[0]);
    expect(oV.posNedM[1]).toBe(qV.posNedM[1]);
    expect(oV.posNedM[2]).toBe(qV.posNedM[2]);
    expect(oV.speedMS).toBe(qV.speedMS);
  });
});
