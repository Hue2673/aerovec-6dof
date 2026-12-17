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

    it(`2. [${spec.id}] 6000m parametric spin entry (|r| >= 45 deg/s, alpha >= 45 deg) and TVC recovery in <= 10s held >= 3s`, () => {
      // 实施计划 6 节：尾旋测试高度提高至 6000m 且允许关闭触地判定防止掉高撞地
      const { world, id } = createTvcWorld(spec, 0.35, 6000, true);

      let enteredSpin = false;
      let peakYawRateDegS = 0;
      let peakAlphaDeg = 0;

      // 阶段 A（最多 10s）：Ma 0.35 慢车、关闭包线保护、满拉抬头 + 满偏航进入尾旋
      for (let step = 0; step < 100; step++) {
        world.setFighterPilotCommand(id, {
          mode: 'spin_entry',
          pitchStick: 1.0,
          rollStick: 0.4,
          yawPedal: 1.0,
          throttle: 0.05
        });
        world.advanceSeconds(0.1);
        const tel = world.getFighterTelemetry(id);
        const aDeg = tel.alphaRad * RAD2DEG;
        const absRDegS = Math.abs(tel.omegaBodyRadS[2]! * RAD2DEG);
        if (aDeg > peakAlphaDeg) peakAlphaDeg = aDeg;
        if (absRDegS > peakYawRateDegS) peakYawRateDegS = absRDegS;
        if (absRDegS >= 45.0 && aDeg >= 45.0) {
          enteredSpin = true;
          break;
        }
      }

      expect(enteredSpin).toBe(true);
      expect(peakYawRateDegS).toBeGreaterThanOrEqual(45.0);
      expect(peakAlphaDeg).toBeGreaterThanOrEqual(45.0);

      // 阶段 B（13s 窗口：10s 内改出并连续稳定保持 >= 3s）：
      // 开启矢量尾旋改出，满足 |r| < 5 deg/s 且 alpha < 20 deg 并持续 >= 3s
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
