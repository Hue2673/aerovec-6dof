import { describe, expect, it } from 'vitest';
import {
  SL_BENCHMARK_502_SL_035,
  StevensLewisF16Fixture,
  type ComplexNumber
} from '../../src/index.js';

function complexDistance(a: ComplexNumber, b: ComplexNumber): number {
  return Math.hypot(a.re - b.re, a.im - b.im);
}

function complexMagnitude(a: ComplexNumber): number {
  return Math.hypot(a.re, a.im);
}

/**
 * 在不预设实根/复根顺序的前提下，将实测特征值集合与基准特征值集合做最近一对一匹配，
 * 返回最大相对误差。
 */
function maxMatchedEigenvalueRelError(
  actual: readonly ComplexNumber[],
  expected: readonly ComplexNumber[]
): number {
  expect(actual.length).toBe(expected.length);
  const used = new Array<boolean>(actual.length).fill(false);
  let maxRelErr = 0;

  for (const exp of expected) {
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < actual.length; i++) {
      if (used[i]) continue;
      const d = complexDistance(actual[i]!, exp);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    used[bestIdx] = true;
    const relErr = bestDist / Math.max(1e-9, complexMagnitude(exp));
    if (relErr > maxRelErr) maxRelErr = relErr;
  }
  return maxRelErr;
}

describe('Phase 2a - External Benchmark: Stevens & Lewis F-16 Fixture (SI)', () => {
  it('reproduces 502 ft/s sea-level xcg=0.35 trim (residual < 1e-6) and longitudinal/lateral modal eigenvalues (< 2%)', () => {
    const fixture = new StevensLewisF16Fixture(SL_BENCHMARK_502_SL_035.xcgFraction);
    const trim = fixture.trimLevelFlight(
      SL_BENCHMARK_502_SL_035.airspeedMS,
      SL_BENCHMARK_502_SL_035.altitudeM
    );

    // 1. 配平归一化残差门禁 ||x_dot||_inf < 1e-6
    expect(trim.trimResult.converged).toBe(true);
    expect(trim.trimResult.maxAbsResidual).toBeLessThan(1e-6);

    // 2. 教材配平真值比对：油门 0.1385 ± 0.002，升降舵 -0.759° ± 0.02°，alpha = 2.11° ± 0.01°
    const exp = SL_BENCHMARK_502_SL_035.expectedTrim;
    expect(Math.abs(trim.throttle - exp.throttle)).toBeLessThanOrEqual(exp.throttleTol);
    expect(Math.abs(trim.elevatorDeg - exp.elevatorDeg)).toBeLessThanOrEqual(exp.elevatorDegTol);
    expect(Math.abs(trim.alphaDeg - exp.alphaDeg)).toBeLessThanOrEqual(exp.alphaDegTol);

    // 3. 有限差分线性化与纵横航向主要模态特征值比对（相对误差 < 2%，不预设实根形态）
    const lin = fixture.linearizeAtTrim(
      trim.xTrim8,
      trim.uTrim4,
      SL_BENCHMARK_502_SL_035.altitudeM
    );

    const lonRelErr = maxMatchedEigenvalueRelError(
      lin.longitudinal.eigenvalues,
      SL_BENCHMARK_502_SL_035.expectedLonEigenvalues
    );
    const latRelErr = maxMatchedEigenvalueRelError(
      lin.lateral.eigenvalues,
      SL_BENCHMARK_502_SL_035.expectedLatEigenvalues
    );

    expect(lonRelErr).toBeLessThan(0.02);
    expect(latRelErr).toBeLessThan(0.02);

    // 4. 验证线性化控制效能矩阵 B 严格遵守 AeroVec signConventions：
    //    - 纵向：B[q, deltaE] < 0（正升降舵低头）
    //    - 横航向：B[p, deltaA] > 0（正副翼右滚），B[r, deltaR] < 0（正方向舵左偏）
    const qIdxLon = lin.longitudinal.stateNames.indexOf('q');
    const deIdxLon = lin.longitudinal.inputNames.indexOf('deltaE');
    const B_q_de = lin.longitudinal.B[qIdxLon * lin.longitudinal.inputDim + deIdxLon]!;
    expect(B_q_de).toBeLessThan(0);

    const pIdxLat = lin.lateral.stateNames.indexOf('p');
    const rIdxLat = lin.lateral.stateNames.indexOf('r');
    const daIdxLat = lin.lateral.inputNames.indexOf('deltaA');
    const drIdxLat = lin.lateral.inputNames.indexOf('deltaR');
    const B_p_da = lin.lateral.B[pIdxLat * lin.lateral.inputDim + daIdxLat]!;
    const B_r_dr = lin.lateral.B[rIdxLat * lin.lateral.inputDim + drIdxLat]!;
    expect(B_p_da).toBeGreaterThan(0);
    expect(B_r_dr).toBeLessThan(0);
  });

  it('reproduces CG-shifted trim points (xcg = 0.30 and xcg = 0.38) via AeroEngine moment reference transfer', () => {
    // 教材 Table 3.6-2: xcg = 0.30 -> thtl=0.1485, el=-1.931 deg, alpha=2.255 deg (0.03936 rad)
    const f030 = new StevensLewisF16Fixture(0.30);
    const t030 = f030.trimLevelFlight(SL_BENCHMARK_502_SL_035.airspeedMS, 0);
    expect(t030.trimResult.maxAbsResidual).toBeLessThan(1e-6);
    expect(Math.abs(t030.throttle - 0.1485)).toBeLessThan(0.002);
    expect(Math.abs(t030.elevatorDeg - -1.931)).toBeLessThan(0.02);
    expect(Math.abs(t030.alphaDeg - (0.03936 * 180) / Math.PI)).toBeLessThan(0.02);

    // 教材 Table 3.6-2: xcg = 0.38 -> thtl=0.1325, el=-0.0559 deg, alpha=2.031 deg (0.03544 rad)
    const f038 = new StevensLewisF16Fixture(0.38);
    const t038 = f038.trimLevelFlight(SL_BENCHMARK_502_SL_035.airspeedMS, 0);
    expect(t038.trimResult.maxAbsResidual).toBeLessThan(1e-6);
    expect(Math.abs(t038.throttle - 0.1325)).toBeLessThan(0.002);
    expect(Math.abs(t038.elevatorDeg - -0.0559)).toBeLessThan(0.02);
    expect(Math.abs(t038.alphaDeg - (0.03544 * 180) / Math.PI)).toBeLessThan(0.02);
  });
});
