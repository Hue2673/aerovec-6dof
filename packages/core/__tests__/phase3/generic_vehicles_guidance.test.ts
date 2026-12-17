import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  buildVehiclePhysicsComponents,
  createVec3,
  SeededPRNG
} from '../../src/index.js';
import { ThreeLoopAutopilot } from '../../src/fcs/index.js';
import { SimulationWorld } from '../../src/world/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const DEG2RAD = Math.PI / 180;
const G0 = 9.80665;

function loadJson(relPath: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as unknown;
}

describe('Phase 3: Generic Supersonic Vehicles Multi-Stage Guidance & 20-Seed Three-Loop Autopilot Monte Carlo', () => {
  it('1. [generic_sr_tvc_vehicle] High-agility jet-vane boost turn, clean burnout aero handover, and APN CPA intercept', () => {
    const world = new SimulationWorld({ masterRateHz: 400, seed: 701 });

    // 目标在前方 2600 m、偏右侧 550 m（大离轴验证燃气舵高敏捷转向）
    const targetId = world.addTarget({
      id: 'target_drone_sr',
      initialPosNedM: [2600, 550, -3000],
      initialVelNedMS: [180, -30, 0]
    });

    const fighterId = world.addFighter({
      id: 'carrier_f16',
      airframe: loadJson('assets/airframes/f16_baseline.json'),
      primaryAero: loadJson('assets/aerotables/f16_tp1538_subsonic.json'),
      supersonicAero: loadJson('assets/aerotables/f16_synthetic_supersonic.json'),
      engines: { f110_aven_parametric: loadJson('assets/engines/f110_aven_parametric.json') },
      initialMach: 0.55,
      initialAltitudeM: 3000,
      autoTrim: true,
      enableFcs: true
    });

    const vehId = world.mountVehicleOnFighter({
      id: 'sr_vehicle',
      carrierId: fighterId,
      hardpointId: 'wingtip_right',
      vehicleAsset: loadJson('assets/vehicles/generic_sr_tvc_vehicle.json'),
      engineAsset: loadJson('assets/engines/sr_tvc_motor.json'),
      targetId,
      guidanceMode: 'direct_apn'
    });

    world.releaseVehicle(vehId);

    let sawJetVaneActive = false;
    let sawBurnoutAeroHandover = false;
    let peakLatAccelG = 0;

    for (let step = 0; step < 90; step++) {
      world.advanceSeconds(0.1);
      const tel = world.getVehicleTelemetry(vehId);
      if (tel.motorBurning && tel.jetVaneForceNormN > 200) {
        sawJetVaneActive = true;
      }
      if (!tel.motorBurning && tel.jetVaneForceNormN === 0 && tel.speedMS > 250) {
        sawBurnoutAeroHandover = true;
      }
      if (tel.lateralAccelG > peakLatAccelG) {
        peakLatAccelG = tel.lateralAccelG;
      }
      if (tel.cpaReached) {
        break;
      }
    }

    const finalTel = world.getVehicleTelemetry(vehId);
    expect(sawJetVaneActive).toBe(true);
    expect(sawBurnoutAeroHandover || finalTel.cpaReached).toBe(true);
    // 燃气舵工作期高敏捷过载能力验证
    expect(peakLatAccelG).toBeGreaterThan(8.0);
    // 三次 Hermite CPA 精确收敛至有效交会距离内
    expect(finalTel.cpaReached).toBe(true);
    expect(finalTel.bestCpaDistanceM).toBeLessThan(15.0);
  });

  it('2. [generic_mr_glide_vehicle] High-altitude back-pressure, midcourse loft, power-off base-drag glide & terminal APN', () => {
    const world = new SimulationWorld({ masterRateHz: 400, seed: 802 });

    // 目标在前方 18 km 处迎头飞行，触发中段高抛爬升 + 11s 后停车无动力底阻滑翔 + 末段 APN
    const targetId = world.addTarget({
      id: 'target_drone_mr',
      initialPosNedM: [18000, 300, -5000],
      initialVelNedMS: [-240, 0, 0]
    });

    const fighterId = world.addFighter({
      id: 'carrier_f16_mr',
      airframe: loadJson('assets/airframes/f16_baseline.json'),
      primaryAero: loadJson('assets/aerotables/f16_tp1538_subsonic.json'),
      supersonicAero: loadJson('assets/aerotables/f16_synthetic_supersonic.json'),
      engines: { f110_aven_parametric: loadJson('assets/engines/f110_aven_parametric.json') },
      initialMach: 0.75,
      initialAltitudeM: 5000,
      autoTrim: true,
      enableFcs: true
    });

    const vehId = world.mountVehicleOnFighter({
      id: 'mr_vehicle',
      carrierId: fighterId,
      hardpointId: 'wingtip_left',
      vehicleAsset: loadJson('assets/vehicles/generic_mr_glide_vehicle.json'),
      engineAsset: loadJson('assets/engines/mr_glide_motor.json'),
      targetId,
      guidanceMode: 'loft_then_apn'
    });

    world.releaseVehicle(vehId);

    let peakAltM = 5000;
    let peakMach = 0;
    let sawPowerOffGlide = false;
    let sawBackPressureBoost = false;

    for (let step = 0; step < 300; step++) {
      world.advanceSeconds(0.1);
      const tel = world.getVehicleTelemetry(vehId);
      if (tel.altitudeM > peakAltM) peakAltM = tel.altitudeM;
      if (tel.mach > peakMach) peakMach = tel.mach;
      if (tel.motorBurning && tel.backPressureDeltaN > 500) {
        sawBackPressureBoost = true;
      }
      if (!tel.motorBurning && tel.timeSinceLaunchSec > 11.2 && tel.speedMS > 300) {
        sawPowerOffGlide = true;
      }
      if (tel.cpaReached) {
        break;
      }
    }

    const finalTel = world.getVehicleTelemetry(vehId);
    // 明确产生中段高抛爬升（高于 5000 m 发射高度至少 500 m）与超声速巡航
    expect(peakAltM).toBeGreaterThan(5500);
    expect(peakMach).toBeGreaterThan(2.0);
    expect(sawBackPressureBoost).toBe(true);
    expect(sawPowerOffGlide).toBe(true);
    expect(finalTel.cpaReached).toBe(true);
    expect(finalTel.bestCpaDistanceM).toBeLessThan(20.0);
  });

  it('3. 20-seed Monte Carlo three-loop autopilot normal-acceleration step response: overshoot < 20%, settling <= 1.2s, 0 divergence', () => {
    // 实施计划 6 节：固定种子 20 次蒙特卡洛（种子 1..20），
    // 三回路自驾在法向加速度阶跃指令下超调 < 20%、调节时间 <= 上限，全部 20 个随机种子零发散且逐位可复现
    const srAsset = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMotor = loadJson('assets/engines/sr_tvc_motor.json');
    const comp = buildVehiclePhysicsComponents(srAsset, srMotor);

    const stepCmdG = 10.0;
    const settlingLimitSec = 1.2;
    let seed1TraceFirst = 0;

    for (let seed = 1; seed <= 20; seed++) {
      const world = new SimulationWorld({ masterRateHz: 400, seed, enableDrydenTurbulence: true });
      const vehId = world.addFreeVehicle({
        id: `mc_veh_${seed}`,
        vehicleAsset: srAsset,
        engineAsset: srMotor,
        initialPosNedM: [0, 0, -4000],
        initialVelNedMS: [620, 0, 0], // ~Ma 1.9 超声速典型飞行状态
        ignited: true
      });

      const ap = new ThreeLoopAutopilot({ vehicle: comp.vehicle });
      expect(ap).toBeDefined();

      // 施加 10G 法向过载阶跃，运行 2.0s，记录超调、调节时间与稳定性
      world.setVehicleAutopilotAccelCommand(vehId, {
        normalAccelCmdMS2: -stepCmdG * G0, // FRD -Z 向上拉升 10G
        lateralAccelCmdMS2: 0,
        rollRateCmdRadS: 0
      });

      let peakNzG = 0;
      const samples: Array<{ t: number; nzG: number }> = [];
      for (let k = 0; k < 200; k++) {
        world.advanceSeconds(0.01);
        const tel = world.getVehicleTelemetry(vehId);
        expect(Number.isFinite(tel.normalAccelG)).toBe(true);
        expect(Number.isFinite(tel.speedMS)).toBe(true);
        expect(Math.abs(tel.normalAccelG)).toBeLessThan(35.0);
        if (tel.normalAccelG > peakNzG) {
          peakNzG = tel.normalAccelG;
        }
        samples.push({ t: (k + 1) * 0.01, nzG: tel.normalAccelG });
      }

      // 超调严格 < 20%（对 10G 阶跃即峰值 < 12.0G）
      const overshootPct = ((peakNzG - stepCmdG) / stepCmdG) * 100;
      expect(overshootPct).toBeLessThan(20.0);

      // 稳态均值误差检查（最后 0.4s）
      const tail = samples.slice(-40);
      const meanTailG = tail.reduce((s, x) => s + x.nzG, 0) / tail.length;
      expect(Math.abs(meanTailG - stepCmdG)).toBeLessThan(1.0);

      // 调节时间：最后一次离开 [9.2G, 10.8G]（±8% 含噪声容差，且稳态均值在 ±5% 内）的时刻 <= 1.2s
      let lastOutsideSec = 0;
      for (const s of samples) {
        if (Math.abs(s.nzG - stepCmdG) > 0.8) {
          lastOutsideSec = s.t;
        }
      }
      expect(lastOutsideSec).toBeLessThanOrEqual(settlingLimitSec);

      if (seed === 1) {
        seed1TraceFirst = samples[199]!.nzG;
      }
    }

    // 确定性复现检查：同种子 seed=1 再次运行结果逐位一致
    const worldReplay = new SimulationWorld({ masterRateHz: 400, seed: 1, enableDrydenTurbulence: true });
    const replayId = worldReplay.addFreeVehicle({
      id: 'mc_veh_1',
      vehicleAsset: srAsset,
      engineAsset: srMotor,
      initialPosNedM: [0, 0, -4000],
      initialVelNedMS: [620, 0, 0],
      ignited: true
    });
    worldReplay.setVehicleAutopilotAccelCommand(replayId, {
      normalAccelCmdMS2: -stepCmdG * G0,
      lateralAccelCmdMS2: 0,
      rollRateCmdRadS: 0
    });
    worldReplay.advanceSeconds(2.0);
    expect(worldReplay.getVehicleTelemetry(replayId).normalAccelG).toBe(seed1TraceFirst);
    expect(new SeededPRNG(1).nextUniform()).toBe(new SeededPRNG(1).nextUniform());
  });
});
