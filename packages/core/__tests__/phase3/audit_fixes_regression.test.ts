import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  buildAirframeTurbofanUnits,
  buildVehiclePhysicsComponents,
  createJetVanesEvaluation,
  createVec3,
  JetVanes,
  quatRotateBodyToNed,
  quatToEulerZYX,
  SeededPRNG
} from '../../src/index.js';
import type { AirframeAsset, SolidRocketEngineAsset } from '../../src/index.js';
import {
  FighterTvcFcs,
  ThreeLoopAutopilot,
  VehicleGuidance
} from '../../src/fcs/index.js';
import {
  createSensorSample,
  createTrackerMeasurement,
  SensorBus,
  TrackerSensorModel
} from '../../src/sensors/index.js';
import {
  createHermiteCpaResult,
  SimulationWorld,
  solveCubicHermiteCPA,
  solveCubicHermiteCPAInPlace,
  type SimulationWorldSnapshot
} from '../../src/world/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const G0 = 9.80665;

function loadJson<T = unknown>(relPath: string): T {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as T;
}

describe('Phase 3 Audit Fixes: Independent Regression Suite', () => {
  it('1. [Euler ZYX] Non-zero headings (+90 deg East, -45 deg NW) initialize fighter & free vehicle with zero roll and exact NED velocity alignment', () => {
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const f16Sub = loadJson('assets/aerotables/f16_tp1538_subsonic.json');
    const f16Sup = loadJson('assets/aerotables/f16_synthetic_supersonic.json');
    const f110 = loadJson('assets/engines/f110_aven_parametric.json');

    for (const headingDeg of [90, -45, 135]) {
      const headingRad = headingDeg * DEG2RAD;
      const world = new SimulationWorld({ masterRateHz: 400, seed: 1001 });
      const id = world.addFighter({
        id: `f16_hdg_${headingDeg}`,
        airframe: f16Air,
        primaryAero: f16Sub,
        supersonicAero: f16Sup,
        engines: { f110_aven_parametric: f110 },
        initialMach: 0.5,
        initialAltitudeM: 3000,
        initialHeadingRad: headingRad,
        autoTrim: true,
        enableFcs: true
      });

      const tel0 = world.getFighterTelemetry(id);
      const euler = createVec3();
      quatToEulerZYX(euler, tel0.quat);

      // 滚转 phi 严格为 0，俯仰 theta === alphaInit，偏航 psi === headingRad
      expect(Math.abs(euler[0]!)).toBeLessThan(1e-10);
      expect(Math.abs(euler[1]! - tel0.alphaRad)).toBeLessThan(1e-10);
      expect(Math.abs(euler[2]! - headingRad)).toBeLessThan(1e-10);

      // 初始 NED 速度矢量严格沿目标航向平飞（v_D = 0）
      const speed0 = tel0.airspeedMS;
      expect(tel0.velNedMS[0]!).toBeCloseTo(speed0 * Math.cos(headingRad), 6);
      expect(tel0.velNedMS[1]!).toBeCloseTo(speed0 * Math.sin(headingRad), 6);
      expect(Math.abs(tel0.velNedMS[2]!)).toBeLessThan(1e-6);

      // 推进 1.0s 后，位移方向与目标航向一致且滚转保持稳定
      world.advanceSeconds(1.0);
      const tel1 = world.getFighterTelemetry(id);
      const euler1 = createVec3();
      quatToEulerZYX(euler1, tel1.quat);
      const courseRad = Math.atan2(tel1.posNedM[1]!, tel1.posNedM[0]!);
      expect(Math.abs(courseRad - headingRad)).toBeLessThan(1.5 * DEG2RAD);
      expect(Math.abs(euler1[0]! * RAD2DEG)).toBeLessThan(2.0);
    }

    // 自由飞行验证弹：东向平飞、西北爬升、西南俯冲
    const srVeh = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMot = loadJson('assets/engines/sr_tvc_motor.json');
    const velCases: ReadonlyArray<readonly [number, number, number]> = [
      [0, 600, 0],
      [400, -400, -100],
      [-300, -400, 80]
    ];

    for (let i = 0; i < velCases.length; i++) {
      const vInit = velCases[i]!;
      const world = new SimulationWorld({ masterRateHz: 400, seed: 1100 + i });
      const id = world.addFreeVehicle({
        id: `veh_dir_${i}`,
        vehicleAsset: srVeh,
        engineAsset: srMot,
        initialPosNedM: [0, 0, -4000],
        initialVelNedMS: vInit,
        ignited: true
      });

      const tel = world.getVehicleTelemetry(id);
      const speed = Math.hypot(vInit[0], vInit[1], vInit[2]);
      const euler = createVec3();
      quatToEulerZYX(euler, tel.quat);

      const expectedYaw = Math.atan2(vInit[1], vInit[0]);
      const expectedPitch = Math.asin(-vInit[2] / speed);

      // 零滚转，且机头 +X 单位矢量与初始 NED 速度单位矢量严格重合
      expect(Math.abs(euler[0]!)).toBeLessThan(1e-10);
      expect(Math.abs(euler[1]! - expectedPitch)).toBeLessThan(1e-10);
      expect(Math.abs(euler[2]! - expectedYaw)).toBeLessThan(1e-10);

      expect(tel.velNedMS[0]!).toBeCloseTo(vInit[0], 6);
      expect(tel.velNedMS[1]!).toBeCloseTo(vInit[1], 6);
      expect(tel.velNedMS[2]!).toBeCloseTo(vInit[2], 6);

      const noseNed = createVec3();
      quatRotateBodyToNed(noseNed, tel.quat, createVec3(1, 0, 0));
      expect(noseNed[0]!).toBeCloseTo(vInit[0] / speed, 9);
      expect(noseNed[1]!).toBeCloseTo(vInit[1] / speed, 9);
      expect(noseNed[2]!).toBeCloseTo(vInit[2] / speed, 9);
    }
  });

  it('2. [SensorBus Closed-Loop] Eccentric IMU, delay queue & deterministic noise actively drive 100Hz FCS and 200Hz autopilot with bit-exact reproducibility', () => {
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const f16Sub = loadJson('assets/aerotables/f16_tp1538_subsonic.json');
    const f16Sup = loadJson('assets/aerotables/f16_synthetic_supersonic.json');
    const f110 = loadJson('assets/engines/f110_aven_parametric.json');

    const runFighter = (noisy: boolean, delaySec: number, useEccentricImu: boolean) => {
      const world = new SimulationWorld({ masterRateHz: 400, seed: 2026 });
      const id = world.addFighter({
        id: 'f16_sens',
        airframe: f16Air,
        primaryAero: f16Sub,
        supersonicAero: f16Sup,
        engines: { f110_aven_parametric: f110 },
        initialMach: 0.55,
        initialAltitudeM: 3000,
        autoTrim: true,
        enableFcs: true,
        sensor: {
          noisy,
          delaySec,
          useEccentricImu,
          seed: 7777,
          accelNoiseStdMS2: 0.15,
          gyroNoiseStdRadS: 0.002,
          alphaNoiseStdRad: 0.0015
        }
      });

      world.setFighterPilotCommand(id, {
        mode: 'normal',
        pitchStick: 0.4,
        rollStick: 0.15,
        yawPedal: 0,
        throttle: 0.85
      });
      world.advanceSeconds(0.6);
      const tel = world.getFighterTelemetry(id);
      const sample = world.getFighterSensorSample(id);
      return { tel, sample };
    };

    const cleanCg = runFighter(false, 0, false);
    const cleanEcc = runFighter(false, 0, true);
    const noisyDelayed1 = runFighter(true, 0.02, true);
    const noisyDelayed2 = runFighter(true, 0.02, true);

    // 偏心 IMU 样本与质心真值存在真实杆臂差异
    expect(Math.abs(cleanEcc.sample.imuNzG - cleanEcc.sample.nzG)).toBeGreaterThan(1e-4);
    // 闭环控制真正消费偏心 IMU（导致闭环舵偏与响应与 CG 模式存在可观测差异）
    expect(cleanEcc.tel.deltaERad).not.toBe(cleanCg.tel.deltaERad);

    // 开启噪声与延迟后：元数据正确、闭环轨迹受观测影响且数值稳定、同种子逐位复现
    expect(noisyDelayed1.sample.metadata.isNoisy).toBe(true);
    expect(noisyDelayed1.sample.metadata.delaySec).toBeCloseTo(0.02, 12);
    expect(noisyDelayed1.sample.metadata.sampleTimeSec).toBeGreaterThan(0.5);
    expect(Number.isFinite(noisyDelayed1.tel.nzG)).toBe(true);
    expect(Math.abs(noisyDelayed1.tel.nzG)).toBeLessThan(9.5);
    expect(noisyDelayed1.tel.deltaERad).not.toBe(cleanEcc.tel.deltaERad);
    expect(noisyDelayed1.tel.posNedM[2]).toBe(noisyDelayed2.tel.posNedM[2]);
    expect(noisyDelayed1.tel.deltaERad).toBe(noisyDelayed2.tel.deltaERad);

    // 验证弹 200Hz 自驾闭环接入 SensorBus（偏心 IMU + 延迟 + 确定性噪声）
    const srVeh = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMot = loadJson('assets/engines/sr_tvc_motor.json');
    const runVeh = (noisy: boolean, delaySec: number, useEccentricImu: boolean) => {
      const world = new SimulationWorld({ masterRateHz: 400, seed: 3030 });
      const id = world.addFreeVehicle({
        id: 'sr_sens',
        vehicleAsset: srVeh,
        engineAsset: srMot,
        initialPosNedM: [0, 0, -4000],
        initialVelNedMS: [620, 0, 0],
        ignited: true,
        sensor: {
          noisy,
          delaySec,
          useEccentricImu,
          seed: 8888,
          accelNoiseStdMS2: 0.2,
          gyroNoiseStdRadS: 0.0025
        }
      });
      world.setVehicleAutopilotAccelCommand(id, {
        normalAccelCmdMS2: -10 * G0,
        lateralAccelCmdMS2: 2 * G0,
        rollRateCmdRadS: 0
      });
      world.advanceSeconds(0.5);
      return {
        tel: world.getVehicleTelemetry(id),
        sample: world.getVehicleSensorSample(id)
      };
    };

    const vCleanCg = runVeh(false, 0, false);
    const vCleanEcc = runVeh(false, 0, true);
    const vNoisy1 = runVeh(true, 0.015, true);
    const vNoisy2 = runVeh(true, 0.015, true);

    expect(vCleanEcc.tel.normalAccelG).not.toBe(vCleanCg.tel.normalAccelG);
    expect(vNoisy1.sample.metadata.isNoisy).toBe(true);
    expect(vNoisy1.sample.metadata.delaySec).toBeCloseTo(0.015, 12);
    expect(vNoisy1.tel.normalAccelG).not.toBe(vCleanEcc.tel.normalAccelG);
    expect(Number.isFinite(vNoisy1.tel.normalAccelG)).toBe(true);
    expect(Math.abs(vNoisy1.tel.normalAccelG)).toBeLessThan(25);
    expect(vNoisy1.tel.normalAccelG).toBe(vNoisy2.tel.normalAccelG);
  });

  it('3. [Jet Vanes Polarity] ThreeLoopAutopilot dynamically derives pitch/yaw/roll mixing signs for both +forceAxis and -forceAxis vane configs', () => {
    const srVeh = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMot = loadJson<SolidRocketEngineAsset>('assets/engines/sr_tvc_motor.json');

    // 构造反向 forceAxis 资产（与 createCruciformJetVanesConfig 一致：俯仰舵 [0,0,-1]，偏航舵 [0,-1,0]）
    const flippedMot: SolidRocketEngineAsset = {
      ...srMot,
      jetVanes: {
        ...srMot.jetVanes!,
        vanes: srMot.jetVanes!.vanes.map((v) => ({
          ...v,
          forceAxis: [v.forceAxis[0], -v.forceAxis[1], -v.forceAxis[2]] as [number, number, number]
        }))
      }
    };

    const momentsByCase: Record<string, { pitch: number; yaw: number; roll: number }> = {};

    for (const [label, engAsset] of [
      ['nominal (+Z/+Y)', srMot],
      ['flipped (-Z/-Y)', flippedMot]
    ] as const) {
      const comp = buildVehiclePhysicsComponents(srVeh, engAsset);
      const ap = new ThreeLoopAutopilot({ vehicle: comp.vehicle, engineAsset: comp.engineAsset });
      const jv = new JetVanes({
        id: `jv_${label}`,
        intrinsicLossFraction: comp.engineAsset.jetVanes!.intrinsicLossFraction,
        nozzlePointM: comp.engineAsset.jetVanes!.nozzlePointM,
        vanes: comp.engineAsset.jetVanes!.vanes
      });
      const evalBuf = createJetVanesEvaluation(jv.vaneCount);
      const cgM = createVec3(-0.02, 0, 0);
      const inertia = createVec3(0.2, 42, 42);
      const zeroAccel = createVec3(0, 0, 0);
      const zeroOmega = createVec3(0, 0, 0);

      // (a) 抬头指令（normalAccelCmdMS2 < 0）-> 燃气舵必须产生正俯仰抬头力矩 +My > 0
      ap.reset();
      const outPitch = ap.step({
        dtSec: 0.005,
        command: { normalAccelCmdMS2: -10 * G0, lateralAccelCmdMS2: 0, rollRateCmdRadS: 0 },
        accelBodyMS2: zeroAccel,
        omegaBodyRadS: zeroOmega,
        airspeedMS: 300,
        mach: 0.9,
        dynamicPressurePa: 40000,
        massKg: 85,
        inertiaDiagKgM2: inertia,
        cgXM: cgM[0]!,
        cgM,
        rocketThrustN: 22000
      });
      jv.evaluateInPlace(22000, outPitch.jetVaneCmdsRad, cgM, evalBuf);
      const pitchMom = evalBuf.vaneMomentCgNm[1]!;
      expect(pitchMom).toBeGreaterThan(100);

      // (b) 右偏航指令（lateralAccelCmdMS2 > 0）-> 燃气舵必须产生正右偏力矩 +Mz > 0
      ap.reset();
      const outYaw = ap.step({
        dtSec: 0.005,
        command: { normalAccelCmdMS2: 0, lateralAccelCmdMS2: 10 * G0, rollRateCmdRadS: 0 },
        accelBodyMS2: zeroAccel,
        omegaBodyRadS: zeroOmega,
        airspeedMS: 300,
        mach: 0.9,
        dynamicPressurePa: 40000,
        massKg: 85,
        inertiaDiagKgM2: inertia,
        cgXM: cgM[0]!,
        cgM,
        rocketThrustN: 22000
      });
      jv.evaluateInPlace(22000, outYaw.jetVaneCmdsRad, cgM, evalBuf);
      const yawMom = evalBuf.vaneMomentCgNm[2]!;
      expect(yawMom).toBeGreaterThan(100);

      // (c) 右滚转指令（rollRateCmdRadS > 0）-> 燃气舵差动必须产生正右滚力矩 +Mx > 0
      ap.reset();
      const outRoll = ap.step({
        dtSec: 0.005,
        command: { normalAccelCmdMS2: 0, lateralAccelCmdMS2: 0, rollRateCmdRadS: 2.0 },
        accelBodyMS2: zeroAccel,
        omegaBodyRadS: zeroOmega,
        airspeedMS: 300,
        mach: 0.9,
        dynamicPressurePa: 40000,
        massKg: 85,
        inertiaDiagKgM2: inertia,
        cgXM: cgM[0]!,
        cgM,
        rocketThrustN: 22000
      });
      jv.evaluateInPlace(22000, outRoll.jetVaneCmdsRad, cgM, evalBuf);
      const rollMom = evalBuf.vaneMomentCgNm[0]!;
      expect(rollMom).toBeGreaterThan(10);

      momentsByCase[label] = { pitch: pitchMom, yaw: yawMom, roll: rollMom };
    }

    // 正反 forceAxis 下产生的三轴物理力矩必须严格等价（同向同幅值）
    expect(momentsByCase['flipped (-Z/-Y)']!.pitch).toBeCloseTo(
      momentsByCase['nominal (+Z/+Y)']!.pitch,
      9
    );
    expect(momentsByCase['flipped (-Z/-Y)']!.yaw).toBeCloseTo(
      momentsByCase['nominal (+Z/+Y)']!.yaw,
      9
    );
    expect(momentsByCase['flipped (-Z/-Y)']!.roll).toBeCloseTo(
      momentsByCase['nominal (+Z/+Y)']!.roll,
      9
    );

    // 闭环整弹验证：使用反向 forceAxis 燃气舵仍稳定收敛至 10G 阶跃指令（不发散）
    const world = new SimulationWorld({ masterRateHz: 400, seed: 4040 });
    const id = world.addFreeVehicle({
      id: 'veh_flipped_vanes',
      vehicleAsset: srVeh,
      engineAsset: flippedMot,
      initialPosNedM: [0, 0, -4000],
      initialVelNedMS: [620, 0, 0],
      ignited: true
    });
    world.setVehicleAutopilotAccelCommand(id, {
      normalAccelCmdMS2: -10 * G0,
      lateralAccelCmdMS2: 0,
      rollRateCmdRadS: 0
    });
    world.advanceSeconds(1.5);
    const tel = world.getVehicleTelemetry(id);
    expect(Number.isFinite(tel.normalAccelG)).toBe(true);
    expect(Math.abs(tel.normalAccelG - 10.0)).toBeLessThan(1.0);
  });

  it('4. [Rail Launch & Runway AGL] Accurately integrates relative rail travel/attitude lock and computes AGL relative to groundNedZM', () => {
    const f16Air = loadJson<AirframeAsset>('assets/airframes/f16_baseline.json');
    const f16Sub = loadJson('assets/aerotables/f16_tp1538_subsonic.json');
    const f16Sup = loadJson('assets/aerotables/f16_synthetic_supersonic.json');
    const f110 = loadJson('assets/engines/f110_aven_parametric.json');
    const srVeh = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMot = loadJson('assets/engines/sr_tvc_motor.json');

    // (a) 滑轨离轨运动学与姿态约束验证
    const world = new SimulationWorld({ masterRateHz: 400, seed: 5050 });
    const fighterId = world.addFighter({
      id: 'f16_rail',
      airframe: f16Air,
      primaryAero: f16Sub,
      supersonicAero: f16Sup,
      engines: { f110_aven_parametric: f110 },
      initialMach: 0.55,
      initialAltitudeM: 3000,
      initialOmegaBodyRadS: [0.35, 0, 0],
      autoTrim: true,
      enableFcs: false
    });
    const vehId = world.mountVehicleOnFighter({
      id: 'sr_rail',
      carrierId: fighterId,
      hardpointId: 'wingtip_right',
      vehicleAsset: srVeh,
      engineAsset: srMot
    });
    world.releaseVehicle(vehId);

    expect(world.isVehicleOnRail(vehId)).toBe(true);
    expect(world.getVehicleRailDistanceM(vehId)).toBe(0);

    // 推进 0.025s（火箭刚开始建压）：真实相对位移远小于旧硬编码 15 m/s * 0.025s = 0.375m，
    // 仍在滑轨上、跟随载机滚转角速率，且世界位置被精确约束在载机右翼尖滑轨直线上（零侧向离轨漂移）
    world.advanceSeconds(0.025);
    expect(world.isVehicleOnRail(vehId)).toBe(true);
    const railDistEarly = world.getVehicleRailDistanceM(vehId);
    expect(railDistEarly).toBeGreaterThan(0);
    expect(railDistEarly).toBeLessThan(0.15);
    const fTelEarly = world.getFighterTelemetry(fighterId);
    const vTelEarly = world.getVehicleTelemetry(vehId);
    expect(Math.abs(vTelEarly.omegaBodyRadS[0]! - fTelEarly.omegaBodyRadS[0]!)).toBeLessThan(0.05);

    // 校验滑轨位置几何投影：计算弹体相对挂点在 NED 下的位移，验证垂直于滑轨轴线的偏移 < 1 cm
    const hpRight = f16Air.hardpoints.find((h) => h.id === 'wingtip_right')!;
    const pylonArmNed = createVec3();
    quatRotateBodyToNed(
      pylonArmNed,
      fTelEarly.quat,
      createVec3(hpRight.positionM[0], hpRight.positionM[1], hpRight.positionM[2])
    );
    const railFwdNed = createVec3();
    quatRotateBodyToNed(railFwdNed, fTelEarly.quat, createVec3(1, 0, 0));
    const relN = vTelEarly.posNedM[0]! - (fTelEarly.posNedM[0]! + pylonArmNed[0]!);
    const relE = vTelEarly.posNedM[1]! - (fTelEarly.posNedM[1]! + pylonArmNed[1]!);
    const relD = vTelEarly.posNedM[2]! - (fTelEarly.posNedM[2]! + pylonArmNed[2]!);
    const axialProj = relN * railFwdNed[0]! + relE * railFwdNed[1]! + relD * railFwdNed[2]!;
    const perpErrM = Math.hypot(
      relN - axialProj * railFwdNed[0]!,
      relE - axialProj * railFwdNed[1]!,
      relD - axialProj * railFwdNed[2]!
    );
    expect(Math.abs(axialProj - railDistEarly)).toBeLessThan(0.01);
    expect(perpErrM).toBeLessThan(0.01);

    // 推进至 0.25s（足够完成 2.2m 滑轨加速离轨）：确认顺利离轨
    world.advanceSeconds(0.225);
    expect(world.isVehicleOnRail(vehId)).toBe(false);
    expect(world.getVehicleRailDistanceM(vehId)).toBeGreaterThanOrEqual(2.2);

    // (b) 相对跑道高程 groundNedZM 的真实离地高度 AGL 地面效应验证
    const seaLevelWorld = new SimulationWorld({
      masterRateHz: 400,
      seed: 5100,
      disableGroundContact: true
    });
    const fSeaId = seaLevelWorld.addFighter({
      id: 'f16_sea',
      airframe: f16Air, // groundNedZM = 0 -> 在 1502m MSL 处 AGL = 1502m（无地面效应）
      primaryAero: f16Sub,
      supersonicAero: f16Sup,
      engines: { f110_aven_parametric: f110 },
      initialMach: 0.3,
      initialAltitudeM: 1502,
      initialAlphaRad: 8 * DEG2RAD,
      autoTrim: false,
      enableFcs: false
    });

    const plateauAirframe: AirframeAsset = {
      ...f16Air,
      landingGear: {
        ...f16Air.landingGear,
        groundNedZM: -1500 // 高原跑道海拔 1500m -> 在 1502m MSL 处 AGL = 2m（强地面效应）
      }
    };
    const plateauWorld = new SimulationWorld({
      masterRateHz: 400,
      seed: 5100,
      disableGroundContact: true
    });
    const fPlateauId = plateauWorld.addFighter({
      id: 'f16_plateau',
      airframe: plateauAirframe,
      primaryAero: f16Sub,
      supersonicAero: f16Sup,
      engines: { f110_aven_parametric: f110 },
      initialMach: 0.3,
      initialAltitudeM: 1502,
      initialAlphaRad: 8 * DEG2RAD,
      autoTrim: false,
      enableFcs: false
    });

    const seaTel0 = seaLevelWorld.getFighterTelemetry(fSeaId);
    const plateauTel0 = plateauWorld.getFighterTelemetry(fPlateauId);
    // 同一海拔大气参数下，高原跑道 2m AGL 立即产生 McCormick 地面效应（诱导阻力减小与俯仰力矩变化）
    expect(Math.abs(plateauTel0.nzG - seaTel0.nzG)).toBeGreaterThan(5e-4);

    // 推进 0.5s：地面效应诱导阻力减小 -> 空速更高、下洗低头力矩 -> 迎角显著分离
    seaLevelWorld.advanceSeconds(0.5);
    plateauWorld.advanceSeconds(0.5);
    const seaTel1 = seaLevelWorld.getFighterTelemetry(fSeaId);
    const plateauTel1 = plateauWorld.getFighterTelemetry(fPlateauId);
    expect(plateauTel1.airspeedMS).toBeGreaterThan(seaTel1.airspeedMS);
    expect(Math.abs(plateauTel1.alphaRad - seaTel1.alphaRad)).toBeGreaterThan(1e-3);
  });

  it('5. [1 Hz Snapshot] exportSnapshot -> JSON round-trip -> importSnapshot produces bit-for-bit identical trajectories under Dryden + noisy delayed sensors', () => {
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const f16Sub = loadJson('assets/aerotables/f16_tp1538_subsonic.json');
    const f16Sup = loadJson('assets/aerotables/f16_synthetic_supersonic.json');
    const f110 = loadJson('assets/engines/f110_aven_parametric.json');
    const srVeh = loadJson('assets/vehicles/generic_sr_tvc_vehicle.json');
    const srMot = loadJson('assets/engines/sr_tvc_motor.json');

    const buildWorld = (seed: number) => {
      const world = new SimulationWorld({
        masterRateHz: 400,
        seed,
        enableDrydenTurbulence: true
      });
      const tgtId = world.addTarget({
        id: 'tgt_snap',
        initialPosNedM: [3000, 450, -3200],
        initialVelNedMS: [170, -25, 0],
        accelNedMS2: [0, 3.0, -1.0]
      });
      const fighterId = world.addFighter({
        id: 'f16_snap',
        airframe: f16Air,
        primaryAero: f16Sub,
        supersonicAero: f16Sup,
        engines: { f110_aven_parametric: f110 },
        initialMach: 0.55,
        initialAltitudeM: 3000,
        autoTrim: true,
        enableFcs: true,
        sensor: { noisy: true, delaySec: 0.02, seed: 9101 }
      });
      const vehId = world.mountVehicleOnFighter({
        id: 'sr_snap',
        carrierId: fighterId,
        hardpointId: 'wingtip_right',
        vehicleAsset: srVeh,
        engineAsset: srMot,
        targetId: tgtId,
        guidanceMode: 'direct_apn',
        sensor: { noisy: true, delaySec: 0.01, seed: 9202 }
      });
      return { world, fighterId, vehId };
    };

    const ref = buildWorld(6060);
    ref.world.setFighterPilotCommand(ref.fighterId, {
      mode: 'normal',
      pitchStick: 0.25,
      rollStick: 0.1,
      yawPedal: 0,
      throttle: 0.95
    });
    ref.world.advanceSeconds(0.4);
    ref.world.releaseVehicle(ref.vehId);
    // 推进至 1.0s（处于火箭燃烧、延迟队列填充、Dryden 湍流、制导跟踪和 CPA 追踪中期）
    ref.world.advanceSeconds(0.6);

    const rawSnap = ref.world.exportSnapshot();
    const jsonRoundTrip = JSON.parse(JSON.stringify(rawSnap)) as SimulationWorldSnapshot;

    // 导出快照瞬间记录原世界传感器样本（用于验证 importSnapshot 后未步进即已刷新 sensorSampleScratch）
    const refFighterSensAtSnap = ref.world.getFighterSensorSample(ref.fighterId);
    const refFighterSensCopy = {
      sampleTimeSec: refFighterSensAtSnap.metadata.sampleTimeSec,
      imuNzG: refFighterSensAtSnap.imuNzG,
      nzG: refFighterSensAtSnap.nzG,
      alphaRad: refFighterSensAtSnap.alphaRad,
      imuAx: refFighterSensAtSnap.imuAccelBodyMS2[0]!,
      imuAz: refFighterSensAtSnap.imuAccelBodyMS2[2]!,
      omegaQ: refFighterSensAtSnap.omegaBodyRadS[1]!
    };
    const refVehSensAtSnap = ref.world.getVehicleSensorSample(ref.vehId);
    const refVehSensCopy = {
      sampleTimeSec: refVehSensAtSnap.metadata.sampleTimeSec,
      imuNzG: refVehSensAtSnap.imuNzG,
      nzG: refVehSensAtSnap.nzG,
      imuAz: refVehSensAtSnap.imuAccelBodyMS2[2]!,
      omegaQ: refVehSensAtSnap.omegaBodyRadS[1]!
    };

    // 连续世界继续推进 1.5s
    ref.world.advanceSeconds(1.5);

    // 独立世界以完全不同的初始种子创建，导入 1.0s 快照后先立刻检查传感器样本（未推进任何一步），再推进 1.5s
    const restored = buildWorld(999999);
    restored.world.importSnapshot(jsonRoundTrip);

    const resFighterSensNow = restored.world.getFighterSensorSample(restored.fighterId);
    expect(resFighterSensNow.metadata.isNoisy).toBe(true);
    expect(resFighterSensNow.metadata.delaySec).toBeCloseTo(0.02, 12);
    expect(resFighterSensNow.metadata.sampleTimeSec).toBe(refFighterSensCopy.sampleTimeSec);
    expect(resFighterSensNow.imuNzG).toBe(refFighterSensCopy.imuNzG);
    expect(resFighterSensNow.nzG).toBe(refFighterSensCopy.nzG);
    expect(resFighterSensNow.alphaRad).toBe(refFighterSensCopy.alphaRad);
    expect(resFighterSensNow.imuAccelBodyMS2[0]).toBe(refFighterSensCopy.imuAx);
    expect(resFighterSensNow.imuAccelBodyMS2[2]).toBe(refFighterSensCopy.imuAz);
    expect(resFighterSensNow.omegaBodyRadS[1]).toBe(refFighterSensCopy.omegaQ);

    const resVehSensNow = restored.world.getVehicleSensorSample(restored.vehId);
    expect(resVehSensNow.metadata.isNoisy).toBe(true);
    expect(resVehSensNow.metadata.delaySec).toBeCloseTo(0.01, 12);
    expect(resVehSensNow.metadata.sampleTimeSec).toBe(refVehSensCopy.sampleTimeSec);
    expect(resVehSensNow.imuNzG).toBe(refVehSensCopy.imuNzG);
    expect(resVehSensNow.nzG).toBe(refVehSensCopy.nzG);
    expect(resVehSensNow.imuAccelBodyMS2[2]).toBe(refVehSensCopy.imuAz);
    expect(resVehSensNow.omegaBodyRadS[1]).toBe(refVehSensCopy.omegaQ);

    restored.world.advanceSeconds(1.5);

    expect(restored.world.timeSec).toBe(ref.world.timeSec);

    const fRef = ref.world.getFighterTelemetry(ref.fighterId);
    const fRes = restored.world.getFighterTelemetry(restored.fighterId);
    expect(fRes.stepCount).toBe(fRef.stepCount);
    expect(fRes.massKg).toBe(fRef.massKg);
    expect(fRes.nzG).toBe(fRef.nzG);
    expect(fRes.alphaRad).toBe(fRef.alphaRad);
    expect(fRes.deltaERad).toBe(fRef.deltaERad);
    for (let i = 0; i < 3; i++) {
      expect(fRes.posNedM[i]).toBe(fRef.posNedM[i]);
      expect(fRes.velNedMS[i]).toBe(fRef.velNedMS[i]);
      expect(fRes.omegaBodyRadS[i]).toBe(fRef.omegaBodyRadS[i]);
    }
    for (let i = 0; i < 4; i++) {
      expect(fRes.quat[i]).toBe(fRef.quat[i]);
    }

    const vRef = ref.world.getVehicleTelemetry(ref.vehId);
    const vRes = restored.world.getVehicleTelemetry(restored.vehId);
    expect(vRes.stepCount).toBe(vRef.stepCount);
    expect(vRes.massKg).toBe(vRef.massKg);
    expect(vRes.normalAccelG).toBe(vRef.normalAccelG);
    expect(vRes.bestCpaDistanceM).toBe(vRef.bestCpaDistanceM);
    expect(vRes.cpaReached).toBe(vRef.cpaReached);
    for (let i = 0; i < 3; i++) {
      expect(vRes.posNedM[i]).toBe(vRef.posNedM[i]);
      expect(vRes.velNedMS[i]).toBe(vRef.velNedMS[i]);
      expect(vRes.omegaBodyRadS[i]).toBe(vRef.omegaBodyRadS[i]);
    }
    for (let i = 0; i < 4; i++) {
      expect(vRes.quat[i]).toBe(vRef.quat[i]);
    }
  });

  it('6. [FighterTvcFcs spin_entry] Two-stage spin_entry produces valid bounded surfaces/TVC and stays numerically stable into spin_recovery', () => {
    const harvAir = loadJson<AirframeAsset>('assets/airframes/fa18_harv_tvc.json');
    const harvAero = loadJson('assets/aerotables/fa18_harv_nasa.json');
    const f404 = loadJson('assets/engines/f404_harv_vanes.json');
    const units = buildAirframeTurbofanUnits(harvAir, { f404_harv_vanes: f404 });
    const fcs = new FighterTvcFcs(harvAir, units);
    fcs.initializeTrim(-0.02, 0.4);

    const cgM = createVec3(0, 0, 0);
    const inertia = createVec3(31000, 205000, 230000);
    const thrusts = new Float64Array([65000, 65000]);
    const quat = new Float64Array([1, 0, 0, 0]);

    // 段 1（alpha < 40 deg）：满拉杆突破失速，横向保持阻尼
    const outStage1 = fcs.step({
      dtSec: 0.01,
      pilot: { mode: 'spin_entry', pitchStick: 1.0, rollStick: 0, yawPedal: 1.0, throttle: 0.2 },
      airspeedMS: 105,
      alphaRad: 18 * DEG2RAD,
      betaRad: 0.02,
      mach: 0.32,
      dynamicPressurePa: 5200,
      nzG: 1.4,
      omegaBodyRadS: createVec3(0.05, 0.1, 0),
      quat,
      cgM,
      inertiaDiagKgM2: inertia,
      engineGrossThrustsN: thrusts
    });
    expect(outStage1.deltaECmdRad).toBeCloseTo(harvAir.actuators.elevator.minPos, 9);
    expect(Number.isFinite(outStage1.deltaACmdRad)).toBe(true);
    expect(Number.isFinite(outStage1.deltaRCmdRad)).toBe(true);
    for (const arr of outStage1.nozzleAngleCmdsRad) {
      for (let j = 0; j < arr.length; j++) {
        expect(Number.isFinite(arr[j]!)).toBe(true);
      }
    }

    // 段 2（alpha >= 40 deg）：右偏航满顺方向舵 + 满左反副翼交叉舵；左偏航镜像反转
    const outStage2Right = fcs.step({
      dtSec: 0.01,
      pilot: { mode: 'spin_entry', pitchStick: 1.0, rollStick: 0, yawPedal: 1.0, throttle: 0.1 },
      airspeedMS: 85,
      alphaRad: 55 * DEG2RAD,
      betaRad: 0.05,
      mach: 0.26,
      dynamicPressurePa: 3400,
      nzG: 0.8,
      omegaBodyRadS: createVec3(0.1, 0.05, 0.4),
      quat,
      cgM,
      inertiaDiagKgM2: inertia,
      engineGrossThrustsN: thrusts
    });
    expect(outStage2Right.deltaRCmdRad).toBeCloseTo(harvAir.actuators.rudder.minPos, 9);
    expect(outStage2Right.deltaACmdRad).toBeCloseTo(harvAir.actuators.aileron.minPos, 9);

    const outStage2Left = fcs.step({
      dtSec: 0.01,
      pilot: { mode: 'spin_entry', pitchStick: 1.0, rollStick: 0, yawPedal: -1.0, throttle: 0.1 },
      airspeedMS: 85,
      alphaRad: 55 * DEG2RAD,
      betaRad: -0.05,
      mach: 0.26,
      dynamicPressurePa: 3400,
      nzG: 0.8,
      omegaBodyRadS: createVec3(-0.1, 0.05, -0.4),
      quat,
      cgM,
      inertiaDiagKgM2: inertia,
      engineGrossThrustsN: thrusts
    });
    expect(outStage2Left.deltaRCmdRad).toBeCloseTo(harvAir.actuators.rudder.maxPos, 9);
    expect(outStage2Left.deltaACmdRad).toBeCloseTo(harvAir.actuators.aileron.maxPos, 9);

    // 闭环仿真稳定性测试：6000m 下执行 4s spin_entry，再切入 spin_recovery 顺利改出
    const world = new SimulationWorld({
      masterRateHz: 400,
      seed: 7070,
      disableGroundContact: true
    });
    const id = world.addFighter({
      id: 'harv_spin_entry',
      airframe: harvAir,
      primaryAero: harvAero,
      engines: { f404_harv_vanes: f404 },
      initialMach: 0.35,
      initialAltitudeM: 6000,
      autoTrim: true,
      enableFcs: true
    });

    let peakAlphaDeg = 0;
    let peakAbsYawRateDegS = 0;
    for (let step = 0; step < 40; step++) {
      world.setFighterPilotCommand(id, {
        mode: 'spin_entry',
        pitchStick: 1.0,
        rollStick: 0,
        yawPedal: 1.0,
        throttle: 0.1
      });
      world.advanceSeconds(0.1);
      const tel = world.getFighterTelemetry(id);
      expect(Number.isFinite(tel.alphaRad)).toBe(true);
      expect(Number.isFinite(tel.omegaBodyRadS[2]!)).toBe(true);
      peakAlphaDeg = Math.max(peakAlphaDeg, tel.alphaRad * RAD2DEG);
      peakAbsYawRateDegS = Math.max(peakAbsYawRateDegS, Math.abs(tel.omegaBodyRadS[2]! * RAD2DEG));
    }
    expect(peakAlphaDeg).toBeGreaterThanOrEqual(45.0);
    expect(peakAbsYawRateDegS).toBeGreaterThan(5.0);

    // 切入 spin_recovery 稳定改出
    for (let step = 0; step < 80; step++) {
      world.setFighterPilotCommand(id, {
        mode: 'spin_recovery',
        pitchStick: 0,
        rollStick: 0,
        yawPedal: 0,
        throttle: 0.95
      });
      world.advanceSeconds(0.1);
    }
    const finalTel = world.getFighterTelemetry(id);
    expect(Number.isFinite(finalTel.alphaRad)).toBe(true);
    expect(finalTel.alphaRad * RAD2DEG).toBeLessThan(20.0);
    expect(Math.abs(finalTel.omegaBodyRadS[2]! * RAD2DEG)).toBeLessThan(5.0);
  });

  it('7. [Zero-GC In-Place & Subpath Exports] In-place APIs reuse buffers identically and package subpath exports resolve cleanly', () => {
    // Hermite CPA 原地求解与分配版结果逐位一致且复用输出缓冲
    const p0 = createVec3(-10, 0.8, -0.35);
    const v0 = createVec3(800, -12, 6);
    const p1 = createVec3(10.0125, 0.5025, -0.20125);
    const v1 = createVec3(801, -11.8, 5.9);
    const cpaAlloc = solveCubicHermiteCPA(p0, v0, p1, v1, 0.025);
    const cpaBuf = createHermiteCpaResult();
    const cpaRef = solveCubicHermiteCPAInPlace(p0, v0, p1, v1, 0.025, cpaBuf);
    expect(cpaRef).toBe(cpaBuf);
    expect(cpaRef.distanceM).toBe(cpaAlloc.distanceM);
    expect(cpaRef.tOffsetSec).toBe(cpaAlloc.tOffsetSec);

    // SensorBus / TrackerSensor / VehicleGuidance 原地缓冲复用
    const bus = new SensorBus({ imuPositionM: [1.5, 0, 0], noisy: true, delaySec: 0.01, seed: 11 });
    const sampleBuf = createSensorSample();
    const sOut = bus.sampleInPlace(
      {
        timeSec: 0.01,
        accelCgBodyMS2: createVec3(0, 0, -G0),
        omegaBodyRadS: createVec3(0, 0.2, 0),
        omegaDotBodyRadS2: createVec3(0, 0.5, 0),
        cgM: createVec3(0, 0, 0),
        airspeedMS: 200,
        alphaRad: 0.05,
        betaRad: 0,
        mach: 0.6,
        altitudeM: 3000,
        dynamicPressurePa: 18000,
        quat: new Float64Array([1, 0, 0, 0]),
        posNedM: createVec3(0, 0, -3000),
        velNedMS: createVec3(200, 0, 0)
      },
      sampleBuf
    );
    expect(sOut).toBe(sampleBuf);

    const tracker = new TrackerSensorModel({
      fidelityTier: 'T1',
      fovRad: 5 * DEG2RAD,
      gimbalLimitRad: 60 * DEG2RAD,
      maxTrackRateRadS: 45 * DEG2RAD,
      noiseStdRad: 0.001,
      radomeSlope: -0.02,
      lockRangeM: 20000,
      minBlindRangeM: 50
    });
    const measBuf = createTrackerMeasurement('T1');
    const mOut = tracker.measureInPlace(
      createVec3(0, 0, -3000),
      createVec3(500, 0, 0),
      new Float64Array([1, 0, 0, 0]),
      createVec3(4000, 100, -3000),
      createVec3(-200, 0, 0),
      0.1,
      new SeededPRNG(99),
      measBuf
    );
    expect(mOut).toBe(measBuf);

    const guid = new VehicleGuidance({ mode: 'direct_apn', maxAccelG: 30 });
    const g1 = guid.computeInPlace({
      timeSinceLaunchSec: 0.5,
      guidanceActive: true,
      selfPosNedM: createVec3(0, 0, -3000),
      selfVelNedMS: createVec3(500, 0, 0),
      selfQuat: new Float64Array([1, 0, 0, 0]),
      tracker: mOut
    });
    expect(g1).toBe(guid.output);

    // 验证 packages/core/package.json 子路径导出与编译产物
    const corePkg = loadJson<{ exports: Record<string, { types: string; import: string }> }>(
      'packages/core/package.json'
    );
    for (const sub of ['.', './sensors', './fcs', './world']) {
      expect(corePkg.exports[sub]).toBeDefined();
      expect(existsSync(resolve(REPO_ROOT, 'packages/core', corePkg.exports[sub]!.import))).toBe(
        true
      );
      expect(existsSync(resolve(REPO_ROOT, 'packages/core', corePkg.exports[sub]!.types))).toBe(
        true
      );
    }
  });
});
