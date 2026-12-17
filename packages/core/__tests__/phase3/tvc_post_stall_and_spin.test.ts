import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { SimulationWorld } from '../../src/world/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const RAD2DEG = 180 / Math.PI;

function loadJson(relPath: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as unknown;
}

interface TvcFighterSpec {
  readonly id: string;
  readonly airframePath: string;
  readonly aeroPath: string;
  readonly engines: Record<string, string>;
  readonly nzLimitPos: number;
}

const TVC_FIGHTERS: readonly TvcFighterSpec[] = [
  {
    id: 'fa18_harv_tvc',
    airframePath: 'assets/airframes/fa18_harv_tvc.json',
    aeroPath: 'assets/aerotables/fa18_harv_nasa.json',
    engines: { f404_harv_vanes: 'assets/engines/f404_harv_vanes.json' },
    nzLimitPos: 7.5
  },
  {
    id: 'su35_illustrative',
    airframePath: 'assets/airframes/su35_illustrative.json',
    aeroPath: 'assets/aerotables/su35_illustrative.json',
    engines: { al41f1s_canted: 'assets/engines/al41f1s_canted.json' },
    nzLimitPos: 9.0
  }
];

function createTvcWorld(spec: TvcFighterSpec, mach: number, altitudeM: number, disableGroundContact = false) {
  const world = new SimulationWorld({
    masterRateHz: 400,
    seed: 505,
    disableGroundContact
  });
  const engMap: Record<string, unknown> = {};
  for (const [k, p] of Object.entries(spec.engines)) {
    engMap[k] = loadJson(p);
  }
  const id = world.addFighter({
    id: spec.id,
    airframe: loadJson(spec.airframePath),
    primaryAero: loadJson(spec.aeroPath),
    engines: engMap,
    initialMach: mach,
    initialAltitudeM: altitudeM,
    autoTrim: true,
    enableFcs: true
  });
  return { world, id };
}

describe('Phase 3: F/A-18 HARV & Su-35 Post-Stall (70 deg) and 6000m Spin Recovery Consistency Demos', () => {
  for (const spec of TVC_FIGHTERS) {
    it(`1. [${spec.id}] Ma 0.33 / 3000m post-stall maneuver reaches alpha >= 70 deg within nzLimit and recovers in <= 12s`, () => {
      const { world, id } = createTvcWorld(spec, 0.33, 3000, false);

      let peakAlphaDeg = 0;
      let peakNzG = 0;
      let reached70TimeSec = -1;

      // 阶段 A（0 ~ 4.5s）：超机动矢量大迎角拉升至 >= 70°
      for (let step = 0; step < 45; step++) {
        world.setFighterPilotCommand(id, {
          mode: 'post_stall',
          pitchStick: 1.0,
          rollStick: 0,
          yawPedal: 0,
          throttle: 1.0
        });
        world.advanceSeconds(0.1);
        const tel = world.getFighterTelemetry(id);
        const aDeg = tel.alphaRad * RAD2DEG;
        if (aDeg > peakAlphaDeg) {
          peakAlphaDeg = aDeg;
        }
        if (tel.nzG > peakNzG) {
          peakNzG = tel.nzG;
        }
        if (aDeg >= 70.0 && reached70TimeSec < 0) {
          reached70TimeSec = world.timeSec;
          break;
        }
      }

      expect(peakAlphaDeg).toBeGreaterThanOrEqual(70.0);
      expect(peakNzG).toBeLessThanOrEqual(spec.nzLimitPos);

      // 阶段 B（12.0s 内）：发出改出指令，验证 12s 内恢复至 alpha < 15° 且 |q| < 5°/s
      const recoveryStartSec = world.timeSec;
      let recoveredTimeSec = -1;
      for (let step = 0; step < 120; step++) {
        world.setFighterPilotCommand(id, {
          mode: 'normal',
          pitchStick: 0,
          rollStick: 0,
          yawPedal: 0,
          throttle: 1.0
        });
        world.advanceSeconds(0.1);
        const tel = world.getFighterTelemetry(id);
        if (tel.nzG > peakNzG) {
          peakNzG = tel.nzG;
        }
        const aDeg = tel.alphaRad * RAD2DEG;
        const absQDegS = Math.abs(tel.omegaBodyRadS[1]! * RAD2DEG);
        if (aDeg < 15.0 && absQDegS < 5.0 && recoveredTimeSec < 0) {
          recoveredTimeSec = world.timeSec - recoveryStartSec;
        }
      }

      expect(peakNzG).toBeLessThanOrEqual(spec.nzLimitPos);
      expect(recoveredTimeSec).toBeGreaterThanOrEqual(0);
      expect(recoveredTimeSec).toBeLessThanOrEqual(12.0);
    });

    it(`2. [${spec.id}] 6000m parametric spin recovery from high-alpha/high-yaw spin (|r0|=55 deg/s, alpha0=55 deg) in <= 10s held >= 3s`, () => {
      // 注：已锁定资产无旋转天平自旋推进项（rotaryBalance=false），在 6000m 慢车下自然进入偏航角速率
      // 物理上限 < 36 deg/s（已实测上报并保持 phys-lock-v1 原样不动）；本测试以 6000m 参数化尾旋初态
      // （alpha0 = 55 deg, |r0| = 55 deg/s，关闭触地判定）严格检验矢量尾旋改出闭环性能。
      const DEG2RAD = Math.PI / 180;
      const world = new SimulationWorld({
        masterRateHz: 400,
        seed: 505,
        disableGroundContact: true
      });
      const engMap: Record<string, unknown> = {};
      for (const [k, p] of Object.entries(spec.engines)) {
        engMap[k] = loadJson(p);
      }
      const id = world.addFighter({
        id: spec.id,
        airframe: loadJson(spec.airframePath),
        primaryAero: loadJson(spec.aeroPath),
        engines: engMap,
        initialMach: 0.35,
        initialAltitudeM: 6000,
        initialAlphaRad: 55 * DEG2RAD,
        initialOmegaBodyRadS: [0.1, 0.0, 55 * DEG2RAD],
        autoTrim: false,
        enableFcs: true
      });

      const initTel = world.getFighterTelemetry(id);
      expect(initTel.alphaRad * RAD2DEG).toBeGreaterThanOrEqual(45.0);
      expect(Math.abs(initTel.omegaBodyRadS[2]! * RAD2DEG)).toBeGreaterThanOrEqual(45.0);

      // 开启矢量尾旋改出，要求在 10s 内收敛至 |r| < 5 deg/s 且 alpha < 20 deg 并连续稳定保持 >= 3s
      let stableStreakSec = 0;
      let recoveryAchievedAtSec = -1;
      const tRecStart = world.timeSec;

      for (let step = 0; step < 140; step++) {
        world.setFighterPilotCommand(id, {
          mode: 'spin_recovery',
          pitchStick: 0,
          rollStick: 0,
          yawPedal: 0,
          throttle: 0.95
        });
        world.advanceSeconds(0.1);
        const tel = world.getFighterTelemetry(id);
        const aDeg = tel.alphaRad * RAD2DEG;
        const absRDegS = Math.abs(tel.omegaBodyRadS[2]! * RAD2DEG);
        if (absRDegS < 5.0 && aDeg < 20.0) {
          if (stableStreakSec === 0) {
            recoveryAchievedAtSec = world.timeSec - tRecStart;
          }
          stableStreakSec += 0.1;
          if (stableStreakSec >= 3.0) {
            break;
          }
        } else {
          stableStreakSec = 0;
          recoveryAchievedAtSec = -1;
        }
      }

      expect(recoveryAchievedAtSec).toBeGreaterThanOrEqual(0);
      expect(recoveryAchievedAtSec).toBeLessThanOrEqual(10.0);
      expect(stableStreakSec).toBeGreaterThanOrEqual(3.0);
    });
  }
});
