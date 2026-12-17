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

function createF16World(mach: number, altitudeM: number, seed = 101) {
  const world = new SimulationWorld({ masterRateHz: 400, seed });
  const id = world.addFighter({
    id: 'f16',
    airframe: loadJson('assets/airframes/f16_baseline.json'),
    primaryAero: loadJson('assets/aerotables/f16_tp1538_subsonic.json'),
    supersonicAero: loadJson('assets/aerotables/f16_synthetic_supersonic.json'),
    engines: { f110_aven_parametric: loadJson('assets/engines/f110_aven_parametric.json') },
    initialMach: mach,
    initialAltitudeM: altitudeM,
    autoTrim: true,
    enableFcs: true
  });
  return { world, id };
}

describe('Phase 3: F-16 Closed-Loop Subsonic Envelope, Deep Stall & Synthetic 9G Consistency Demo', () => {
  it('1. Subsonic wind_tunnel envelope (M=0.40 & M=0.55) remains closed-loop stable under 100Hz discrete ZOH FCS', () => {
    for (const mach of [0.40, 0.55]) {
      const { world, id } = createF16World(mach, 3000, 100 + Math.round(mach * 100));

      // 保持平飞 + 中段 2.5G 过载阶跃 + 回中，共 6.0 s
      let maxAbsNz = 0;
      let sawWindTunnel = false;
      for (let step = 0; step < 60; step++) {
        const t = step * 0.1;
        const pitchStick = t >= 1.0 && t < 2.5 ? 0.22 : 0.0;
        const rollStick = t >= 3.0 && t < 3.8 ? 0.25 : 0.0;
        world.setFighterPilotCommand(id, {
          mode: 'normal',
          pitchStick,
          rollStick,
          yawPedal: 0,
          throttle: 0.65
        });
        world.advanceSeconds(0.1);
        const tel = world.getFighterTelemetry(id);
        expect(Number.isFinite(tel.airspeedMS)).toBe(true);
        expect(Number.isFinite(tel.alphaRad)).toBe(true);
        if (tel.activeFidelity === 'wind_tunnel') {
          sawWindTunnel = true;
        }
        if (Math.abs(tel.nzG) > maxAbsNz) {
          maxAbsNz = Math.abs(tel.nzG);
        }
      }

      const finalTel = world.getFighterTelemetry(id);
      expect(sawWindTunnel).toBe(true);
      // 包线保护有效：绝不超过 F-16 9G 限制，回中后俯仰角速率收敛稳定
      expect(maxAbsNz).toBeLessThanOrEqual(9.2);
      expect(Math.abs(finalTel.omegaBodyRadS[1]! * RAD2DEG)).toBeLessThan(8.0);
      expect(Math.abs(finalTel.alphaRad * RAD2DEG)).toBeLessThan(26.0);
    }
  });

  it('2. Disabling envelope protection and pulling full aft stick enters real NASA TP-1538 deep stall regime', () => {
    const { world, id } = createF16World(0.38, 4500, 202);

    let peakAlphaDeg = 0;
    let sawWindTunnelHighAlpha = false;
    for (let step = 0; step < 80; step++) {
      world.setFighterPilotCommand(id, {
        mode: 'envelope_off',
        pitchStick: 1.0, // 关闭包线保护后满拉杆
        rollStick: 0,
        yawPedal: 0,
        throttle: 0.15
      });
      world.advanceSeconds(0.1);
      const tel = world.getFighterTelemetry(id);
      const aDeg = tel.alphaRad * RAD2DEG;
      if (aDeg > peakAlphaDeg) {
        peakAlphaDeg = aDeg;
      }
      if (aDeg >= 45 && tel.activeFidelity === 'wind_tunnel') {
        sawWindTunnelHighAlpha = true;
      }
    }

    // 真实 NASA TP-1538 气动特性：关闭迎角保护强拉可突破失速并进入深失速高迎角区间
    expect(peakAlphaDeg).toBeGreaterThanOrEqual(45.0);
    expect(sawWindTunnelHighAlpha).toBe(true);
  });

  it('3. Synthetic supersonic extension consistency demo: Ma 0.85 / 3000m tracks 9G command with < 0.2g steady error', () => {
    const { world, id } = createF16World(0.85, 3000, 303);

    // 满拉杆（normal 模式下对应指令 nzLimit.positiveG = 9.0G）并全加力保速
    let peakNzG = 0;
    const steadyWindowNz: number[] = [];
    let sawSyntheticTag = false;

    for (let step = 0; step < 35; step++) {
      const t = step * 0.1;
      world.setFighterPilotCommand(id, {
        mode: 'normal',
        pitchStick: 1.0,
        rollStick: 0,
        yawPedal: 0,
        throttle: 1.0
      });
      world.advanceSeconds(0.1);
      const tel = world.getFighterTelemetry(id);
      if (tel.activeFidelity === 'synthetic_extension') {
        sawSyntheticTag = true;
      }
      if (tel.nzG > peakNzG) {
        peakNzG = tel.nzG;
      }
      // 1.2s ~ 2.2s 为瞬时 9G 平台跟踪稳态窗口（在能量掉光前）
      if (t >= 1.2 && t <= 2.2) {
        steadyWindowNz.push(tel.nzG);
      }
    }

    const avgSteadyNz =
      steadyWindowNz.reduce((acc, v) => acc + v, 0) / Math.max(1, steadyWindowNz.length);

    expect(sawSyntheticTag).toBe(true);
    expect(peakNzG).toBeGreaterThanOrEqual(8.8);
    expect(Math.abs(avgSteadyNz - 9.0)).toBeLessThan(0.2);
  });
});
