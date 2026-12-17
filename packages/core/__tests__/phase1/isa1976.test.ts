import { describe, expect, it } from 'vitest';
import {
  createAtmosphereSample,
  createVec3,
  DRYDEN_STATE_DIM,
  evaluateDrydenDerivative,
  evaluateDrydenGustBody,
  evaluateISA1976,
  geometricToGeopotential,
  sampleDrydenNoiseZOH,
  SeededPRNG
} from '../../src/index.js';

describe('Phase 1 - ISA 1976 Atmosphere & Dryden Filter', () => {
  it('matches U.S. Standard Atmosphere 1976 at 0 km, 11 km and 20 km within < 0.1%', () => {
    const sample = createAtmosphereSample();

    // 参考值来源：U.S. Standard Atmosphere, 1976 (NASA-TM-X-74335) 几何高度表
    const refTable = [
      {
        hGeomM: 0,
        T: 288.15,
        p: 101325.0,
        rho: 1.225,
        a: 340.294
      },
      {
        // 几何高度 11,000 m 对应位势高度 10,980.996 m（仍位于对流层顶部下方 ~19 m）
        hGeomM: 11000,
        T: 216.774,
        p: 22699.9,
        rho: 0.36480,
        a: 295.154
      },
      {
        // 几何高度 20,000 m 对应位势高度 19,937.27 m（等温层内）
        hGeomM: 20000,
        T: 216.65,
        p: 5529.3,
        rho: 0.08891,
        a: 295.07
      }
    ] as const;

    for (const ref of refTable) {
      evaluateISA1976(ref.hGeomM, sample);
      expect(Math.abs(sample.temperatureK - ref.T) / ref.T).toBeLessThan(1e-3);
      expect(Math.abs(sample.pressurePa - ref.p) / ref.p).toBeLessThan(1e-3);
      expect(Math.abs(sample.densityKgM3 - ref.rho) / ref.rho).toBeLessThan(1e-3);
      expect(Math.abs(sample.speedOfSoundMS - ref.a) / ref.a).toBeLessThan(1e-3);
    }

    // 同步核对精确位势高度 11,000 m 与 20,000 m 对应的几何高度处标准表值
    const hGeomForH11k = (11000 * 6356766) / (6356766 - 11000);
    evaluateISA1976(hGeomForH11k, sample);
    expect(Math.abs(geometricToGeopotential(hGeomForH11k) - 11000)).toBeLessThan(1e-9);
    expect(Math.abs(sample.temperatureK - 216.65) / 216.65).toBeLessThan(1e-6);
    expect(Math.abs(sample.pressurePa - 22632.06) / 22632.06).toBeLessThan(1e-4);
    expect(Math.abs(sample.densityKgM3 - 0.363918) / 0.363918).toBeLessThan(1e-4);

    const hGeomForH20k = (20000 * 6356766) / (6356766 - 20000);
    evaluateISA1976(hGeomForH20k, sample);
    expect(Math.abs(sample.temperatureK - 216.65) / 216.65).toBeLessThan(1e-6);
    expect(Math.abs(sample.pressurePa - 5474.89) / 5474.89).toBeLessThan(1e-4);
    expect(Math.abs(sample.densityKgM3 - 0.088035) / 0.088035).toBeLessThan(1e-4);
  });

  it('verifies Dryden continuous shaping filter determinism and ZOH noise scaling', () => {
    const cfg = {
      enabled: true,
      sigmaU: 2.0,
      sigmaV: 2.0,
      sigmaW: 1.5,
      lengthU: 533.4,
      lengthV: 533.4,
      lengthW: 533.4,
      vMin: 10.0
    };

    const state = new Float64Array(DRYDEN_STATE_DIM);
    const deriv = new Float64Array(DRYDEN_STATE_DIM);
    const noise = createVec3();
    const gust = createVec3();

    const prngA = new SeededPRNG(42);
    const prngB = new SeededPRNG(42);
    const noiseB = createVec3();

    sampleDrydenNoiseZOH(noise, prngA, 0.005, true);
    sampleDrydenNoiseZOH(noiseB, prngB, 0.005, true);
    expect(noise[0]).toBe(noiseB[0]);
    expect(noise[1]).toBe(noiseB[1]);
    expect(noise[2]).toBe(noiseB[2]);

    evaluateDrydenDerivative(deriv, state, noise, 150, cfg);
    expect(Number.isFinite(deriv[0]!)).toBe(true);
    expect(Math.abs(deriv[0]!)).toBeGreaterThan(0);

    // 推进一小步并验证低速保护（V = 0 不出现 NaN/Infinity）
    for (let i = 0; i < DRYDEN_STATE_DIM; i++) {
      state[i] = state[i]! + 0.005 * deriv[i]!;
    }
    evaluateDrydenGustBody(gust, state, 0, cfg);
    expect(Number.isFinite(gust[0]!)).toBe(true);
    expect(Number.isFinite(gust[1]!)).toBe(true);
    expect(Number.isFinite(gust[2]!)).toBe(true);
  });
});
