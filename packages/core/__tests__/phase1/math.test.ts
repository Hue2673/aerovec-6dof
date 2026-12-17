import { describe, expect, it } from 'vitest';
import {
  bodyToStability,
  bodyToWind,
  computeAirData,
  createHuntCursor,
  createMat3,
  createQuat,
  createVec3,
  evaluateContinuousActuatorDerivative,
  interiorBlendWeight,
  interp1D,
  interp2D,
  interp3D,
  interp4D,
  isActuatorContinuousSafe,
  mat3Invert,
  mat3Mul,
  mat3MulVec,
  projectActuatorPosition,
  quatFromEulerZYX,
  quatMul,
  quatNormalize,
  quatRotateBodyToNed,
  quatRotateNedToBody,
  quatToBodyToNedMat3,
  quatToEulerZYX,
  SeededPRNG,
  stabilityToBody,
  stepExactDiscreteActuator,
  vec3Cross,
  vec3Norm,
  windToBody
} from '../../src/index.js';

describe('Phase 1 - Math, Coordinates, Hunt Interpolation & PRNG', () => {
  it('verifies quaternion <-> DCM <-> Euler ZYX and FRD/NED round-trip within < 1e-12', () => {
    const cases = [
      [0.35, -0.42, 1.15],
      [-1.2, 0.78, -2.5],
      [2.8, -0.15, 0.05],
      [0, 0, 0]
    ] as const;

    const qAtt = createQuat();
    const eulerOut = createVec3();
    const dcm = createMat3();
    const vOrig = createVec3(123.4, -56.7, 89.01);
    const vNedFromQuat = createVec3();
    const vNedFromDcm = createVec3();
    const vBodyRoundTrip = createVec3();
    const vNorm = vec3Norm(vOrig);

    for (const [phi, theta, psi] of cases) {
      quatFromEulerZYX(qAtt, phi, theta, psi);
      quatNormalize(qAtt, qAtt);

      quatToEulerZYX(eulerOut, qAtt);
      expect(Math.abs(eulerOut[0]! - phi)).toBeLessThan(1e-12);
      expect(Math.abs(eulerOut[1]! - theta)).toBeLessThan(1e-12);
      expect(Math.abs(eulerOut[2]! - psi)).toBeLessThan(1e-12);

      quatToBodyToNedMat3(dcm, qAtt);
      quatRotateBodyToNed(vNedFromQuat, qAtt, vOrig);
      mat3MulVec(vNedFromDcm, dcm, vOrig);

      for (let i = 0; i < 3; i++) {
        expect(Math.abs(vNedFromQuat[i]! - vNedFromDcm[i]!) / vNorm).toBeLessThan(1e-12);
      }

      quatRotateNedToBody(vBodyRoundTrip, qAtt, vNedFromQuat);
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(vBodyRoundTrip[i]! - vOrig[i]!) / vNorm).toBeLessThan(1e-12);
      }
    }
  });

  it('verifies quaternion Hamilton product composition matches sequential rotations (< 1e-12)', () => {
    const q1 = createQuat();
    const q2 = createQuat();
    const q12 = createQuat();
    quatFromEulerZYX(q1, 0.25, -0.3, 0.7);
    quatFromEulerZYX(q2, -0.4, 0.6, -1.1);
    quatMul(q12, q1, q2);

    const v = createVec3(15.2, -31.8, 7.4);
    const vSeq = createVec3();
    const vComp = createVec3();
    quatRotateBodyToNed(vSeq, q2, v);
    quatRotateBodyToNed(vSeq, q1, vSeq);
    quatRotateBodyToNed(vComp, q12, v);

    const norm = vec3Norm(v);
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(vSeq[i]! - vComp[i]!) / norm).toBeLessThan(1e-12);
    }
  });

  it('verifies FRD <-> Stability <-> Wind round-trip and AirData consistency (< 1e-12)', () => {
    const alpha = 0.37;
    const beta = -0.19;
    const vBody = createVec3(180 * Math.cos(alpha) * Math.cos(beta), 180 * Math.sin(beta), 180 * Math.sin(alpha) * Math.cos(beta));
    const air = { airspeed: 0, alpha: 0, beta: 0 };
    computeAirData(air, vBody);
    expect(Math.abs(air.airspeed - 180) / 180).toBeLessThan(1e-12);
    expect(Math.abs(air.alpha - alpha)).toBeLessThan(1e-12);
    expect(Math.abs(air.beta - beta)).toBeLessThan(1e-12);

    const vWind = createVec3();
    const vBack = createVec3();
    bodyToWind(vWind, vBody, alpha, beta);
    expect(Math.abs(vWind[0]! - 180) / 180).toBeLessThan(1e-12);
    expect(Math.abs(vWind[1]!)).toBeLessThan(1e-12);
    expect(Math.abs(vWind[2]!)).toBeLessThan(1e-12);

    windToBody(vBack, vWind, alpha, beta);
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(vBack[i]! - vBody[i]!) / 180).toBeLessThan(1e-12);
    }

    const vStab = createVec3();
    bodyToStability(vStab, vBody, alpha);
    stabilityToBody(vBack, vStab, alpha);
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(vBack[i]! - vBody[i]!) / 180).toBeLessThan(1e-12);
    }

    // 零速保护
    const vZero = createVec3(0, 0, 0);
    computeAirData(air, vZero);
    expect(air.airspeed).toBe(0);
    expect(air.alpha).toBe(0);
    expect(air.beta).toBe(0);
  });

  it('verifies Mat3 analytical inverse with non-zero I_xz coupling (< 1e-12)', () => {
    const I = new Float64Array([
      12875.0, -120.5, -1331.4,
      -120.5, 75674.0, -45.2,
      -1331.4, -45.2, 85552.0
    ]);
    const Iinv = createMat3();
    const prod = createMat3();
    mat3Invert(Iinv, I);
    mat3Mul(prod, I, Iinv);

    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const expected = r === c ? 1 : 0;
        expect(Math.abs(prod[r * 3 + c]! - expected)).toBeLessThan(1e-12);
      }
    }

    // 叉积别名安全
    const a = createVec3(1, 2, 3);
    const b = createVec3(4, 5, 6);
    vec3Cross(a, a, b);
    expect(a[0]).toBeCloseTo(-3, 12);
    expect(a[1]).toBeCloseTo(6, 12);
    expect(a[2]).toBeCloseTo(-3, 12);
  });

  it('verifies Hunt 1D/2D/3D/4D multilinear interpolation, boundary clamping and interiorBlendWeight', () => {
    const g0 = new Float64Array([0, 1, 3, 6]);
    const g1 = new Float64Array([-2, 0, 4]);
    const g2 = new Float64Array([0.2, 0.8]);
    const g3 = new Float64Array([-10, 10]);

    // 线性场 f(x0,x1,x2,x3) = 2*x0 - 3*x1 + 5*x2 + 0.5*x3 + 1 在多线性插值下应精确无误差
    const f1 = new Float64Array(g0.length);
    for (let i = 0; i < g0.length; i++) f1[i] = 2 * g0[i]! + 1;

    const cursor1 = createHuntCursor(1);
    expect(interp1D(g0, f1, 2.25, cursor1)).toBeCloseTo(2 * 2.25 + 1, 12);
    // 严格钳位不外推
    expect(interp1D(g0, f1, -5, cursor1)).toBeCloseTo(f1[0]!, 12);
    expect(interp1D(g0, f1, 99, cursor1)).toBeCloseTo(f1[f1.length - 1]!, 12);

    const f2 = new Float64Array(g0.length * g1.length);
    for (let i = 0; i < g0.length; i++) {
      for (let j = 0; j < g1.length; j++) {
        f2[i * g1.length + j] = 2 * g0[i]! - 3 * g1[j]! + 1;
      }
    }
    const cursor2 = createHuntCursor(2);
    expect(interp2D(g0, g1, f2, 4.5, 1.5, cursor2)).toBeCloseTo(2 * 4.5 - 3 * 1.5 + 1, 12);

    const f3 = new Float64Array(g0.length * g1.length * g2.length);
    for (let i = 0; i < g0.length; i++) {
      for (let j = 0; j < g1.length; j++) {
        for (let k = 0; k < g2.length; k++) {
          f3[(i * g1.length + j) * g2.length + k] = 2 * g0[i]! - 3 * g1[j]! + 5 * g2[k]! + 1;
        }
      }
    }
    const cursor3 = createHuntCursor(3);
    expect(interp3D(g0, g1, g2, f3, 2.5, -0.5, 0.5, cursor3)).toBeCloseTo(
      2 * 2.5 - 3 * -0.5 + 5 * 0.5 + 1,
      12
    );

    const f4 = new Float64Array(g0.length * g1.length * g2.length * g3.length);
    for (let i = 0; i < g0.length; i++) {
      for (let j = 0; j < g1.length; j++) {
        for (let k = 0; k < g2.length; k++) {
          for (let l = 0; l < g3.length; l++) {
            const idx = ((i * g1.length + j) * g2.length + k) * g3.length + l;
            f4[idx] = 2 * g0[i]! - 3 * g1[j]! + 5 * g2[k]! + 0.5 * g3[l]! + 1;
          }
        }
      }
    }
    const cursor4 = createHuntCursor(4);
    expect(interp4D(g0, g1, g2, g3, f4, 1.8, 2.0, 0.65, -3.0, cursor4)).toBeCloseTo(
      2 * 1.8 - 3 * 2.0 + 5 * 0.65 + 0.5 * -3.0 + 1,
      12
    );

    // 内侧过渡带权重：表外恒 0，核心区恒 1，内侧过渡带单调光滑
    expect(interiorBlendWeight(-11, -10, 45, 5)).toBe(0);
    expect(interiorBlendWeight(-10, -10, 45, 5)).toBe(0);
    expect(interiorBlendWeight(45, -10, 45, 5)).toBe(0);
    expect(interiorBlendWeight(50, -10, 45, 5)).toBe(0);
    expect(interiorBlendWeight(-5, -10, 45, 5)).toBe(1);
    expect(interiorBlendWeight(20, -10, 45, 5)).toBe(1);
    expect(interiorBlendWeight(40, -10, 45, 5)).toBe(1);
    expect(interiorBlendWeight(42.5, -10, 45, 5)).toBeCloseTo(0.5, 12);
    expect(interiorBlendWeight(-7.5, -10, 45, 5)).toBeCloseTo(0.5, 12);
  });

  it('verifies SeededPRNG determinism, snapshot restore and Actuator stiffness gate', () => {
    const p1 = new SeededPRNG(20261217);
    const p2 = new SeededPRNG(20261217);
    for (let i = 0; i < 50; i++) {
      expect(p1.nextUniform()).toBe(p2.nextUniform());
    }
    const snap = p1.getState();
    const g1 = p1.nextGaussian();
    const g2 = p1.nextGaussian();
    p1.setState(snap);
    expect(p1.nextGaussian()).toBe(g1);
    expect(p1.nextGaussian()).toBe(g2);

    // 连续/离散作动器刚性门禁 tau >= 4 * dt
    expect(isActuatorContinuousSafe(0.05, 0.005)).toBe(true);
    expect(isActuatorContinuousSafe(0.015, 0.005)).toBe(false);

    const fastSpec = { minPos: -0.5, maxPos: 0.5, maxRate: 10.0, tauSec: 0.005 };
    const nextDiscrete = stepExactDiscreteActuator(0, 0.3, 0.005, fastSpec);
    // 速率限幅 maxStep = 10 * 0.005 = 0.05，而指数阶跃为 0.3*(1-e^-1) = 0.1896，受速率限幅钳制至 0.05
    expect(nextDiscrete).toBeCloseTo(0.05, 12);

    const contSpec = { minPos: -0.4, maxPos: 0.4, maxRate: 1.0, tauSec: 0.05 };
    expect(evaluateContinuousActuatorDerivative(0, 0.3, contSpec)).toBeCloseTo(1.0, 12);
    expect(projectActuatorPosition(0.55, contSpec)).toBe(0.4);
  });
});
