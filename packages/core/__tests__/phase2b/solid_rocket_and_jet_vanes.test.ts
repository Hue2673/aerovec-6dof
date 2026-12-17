import { describe, expect, it } from 'vitest';
import {
  accumulatePropulsionToSixDofLoads,
  computeRocketJetDampingMoment,
  createAtmosphereSample,
  createCruciformJetVanesConfig,
  createJetVanesEvaluation,
  createPropellantGeometrySample,
  createPropulsionOutput,
  createSolidRocketEvalResult,
  createVec3,
  evaluateISA1976,
  ISA_P0,
  JetVanes,
  MassPropertiesModel,
  SixDofBody,
  SolidRocketMotor,
  STATE_IDX_OMEGA
} from '../../src/index.js';

const DEG = Math.PI / 180;

function makeDualStageRocket(): SolidRocketMotor {
  return new SolidRocketMotor({
    id: 'generic_boost_sustain_motor',
    fidelity: 'illustrative',
    provenance: 'unit_test_illustrative_motor',
    // 助推段 0..3.0s (28 kN, 11.2 kg/s)，巡航维持段 3.05..10.0s (6 kN, 2.4 kg/s)
    timeGridSec: new Float64Array([0, 3.0, 3.05, 10.0]),
    seaLevelThrustN: new Float64Array([28_000, 28_000, 6_000, 6_000]),
    massFlowRateKgS: new Float64Array([11.2, 11.2, 2.4, 2.4]),
    burnTimeSec: 10.0,
    nozzleExitAreaM2: 0.0185,
    nozzleExitPointM: [-1.85, 0, 0],
    initialPropellantMassKg: 50.4,
    propellantSchedule: {
      fractionGrid: new Float64Array([0.0, 0.5, 1.0]),
      cgXM: new Float64Array([-0.9, -0.75, -0.6]),
      cgYM: new Float64Array([0, 0, 0]),
      cgZM: new Float64Array([0, 0, 0]),
      ixxKgM2: new Float64Array([0.0, 0.08, 0.16]),
      iyyKgM2: new Float64Array([0.0, 4.5, 9.2]),
      izzKgM2: new Float64Array([0.0, 4.5, 9.2])
    }
  });
}

describe('Phase 2b: SolidRocketMotor back-pressure & JetVanes burnout zeroing', () => {
  it('matches altitude back-pressure T(h) = T_SL(t) + (p_SL - p(h))*A_e within < 1e-12 and yields 0 at burnout', () => {
    const motor = makeDualStageRocket();
    const atm = createAtmosphereSample();
    const res = createSolidRocketEvalResult();
    const cg = createVec3(-0.2, 0, 0);

    const altitudesM = [0, 5_000, 11_000, 20_000, 35_000];
    for (const h of altitudesM) {
      evaluateISA1976(h, atm);

      // 助推段 t = 1.5s
      motor.evaluateInPlace(
        {
          ignited: true,
          burnElapsedSec: 1.5,
          remainingPropellantKg: 35.0,
          ambientPressurePa: atm.pressurePa,
          cgM: cg
        },
        res
      );
      const expectedBackPressure = (ISA_P0 - atm.pressurePa) * motor.nozzleExitAreaM2;
      const expectedThrust = 28_000 + expectedBackPressure;
      expect(res.isBurning).toBe(true);
      expect(Math.abs(res.backPressureDeltaN - expectedBackPressure)).toBeLessThan(1e-12);
      expect(Math.abs(res.thrustN - expectedThrust) / expectedThrust).toBeLessThan(1e-12);
      expect(res.massFlowRateKgS).toBeCloseTo(11.2, 12);

      // 巡航段 t = 6.0s
      motor.evaluateInPlace(
        {
          ignited: true,
          burnElapsedSec: 6.0,
          remainingPropellantKg: 10.0,
          ambientPressurePa: atm.pressurePa,
          cgM: cg
        },
        res
      );
      const expectedSustain = 6_000 + expectedBackPressure;
      expect(Math.abs(res.thrustN - expectedSustain) / expectedSustain).toBeLessThan(1e-12);
      expect(res.massFlowRateKgS).toBeCloseTo(2.4, 12);

      // 熄火态：高空低压下绝不产生幽灵背压推力
      for (const burnoutCase of [
        { ignited: false, burnElapsedSec: 1.0, remainingPropellantKg: 40 },
        { ignited: true, burnElapsedSec: 10.01, remainingPropellantKg: 5 },
        { ignited: true, burnElapsedSec: 4.0, remainingPropellantKg: 0 }
      ]) {
        motor.evaluateInPlace(
          {
            ...burnoutCase,
            ambientPressurePa: atm.pressurePa,
            cgM: cg
          },
          res
        );
        expect(res.isBurning).toBe(false);
        expect(Object.is(res.thrustN, 0)).toBe(true);
        expect(Object.is(res.backPressureDeltaN, 0)).toBe(true);
        expect(Object.is(res.massFlowRateKgS, 0)).toBe(true);
      }
    }

    // 校验装药燃耗质心与自身惯量表插值
    const geom = createPropellantGeometrySample();
    motor.evaluatePropellantGeometryInPlace(25.2, geom); // 50%
    expect(geom.cgM[0]).toBeCloseTo(-0.75, 12);
    expect(geom.inertiaDiagKgM2[1]).toBeCloseTo(4.5, 12);
  });

  it('JetVanes: strictly 0 side force when T = 0, 2-5% intrinsic loss, sin(delta) lift with ~20° stall & cruciform roll', () => {
    const vanes = new JetVanes(
      createCruciformJetVanesConfig({
        id: 'sr_tvc_vanes',
        nozzleXM: -1.85,
        vaneXM: -1.92,
        radialArmM: 0.065,
        intrinsicLossFraction: 0.035, // 3.5% 固有损失（位于 2%~5% 区间）
        perVaneLiftGainK: 0.14,
        inducedDragGain: 0.07,
        stallAngleRad: 20 * DEG,
        actuator: {
          minPos: -30 * DEG,
          maxPos: 30 * DEG,
          maxRate: 400 * DEG,
          tauSec: 0.012
        }
      })
    );
    const out = createJetVanesEvaluation(vanes.vaneCount);
    const cg = createVec3(-0.3, 0, 0);

    // 1. 熄火铁律：T = 0 时无论满偏角如何，侧力、轴向推力、力矩全部严格为 +0
    const fullDeflection = new Float64Array([20 * DEG, 20 * DEG, -20 * DEG, 20 * DEG]);
    vanes.evaluateInPlace(0, fullDeflection, cg, out);
    expect(Object.is(out.axialThrustN, 0)).toBe(true);
    expect(Object.is(out.vaneSideForceBodyN[0], 0)).toBe(true);
    expect(Object.is(out.vaneSideForceBodyN[1], 0)).toBe(true);
    expect(Object.is(out.vaneSideForceBodyN[2], 0)).toBe(true);
    expect(Object.is(out.vaneMomentCgNm[0], 0)).toBe(true);
    expect(Object.is(out.vaneMomentCgNm[1], 0)).toBe(true);
    expect(Object.is(out.vaneMomentCgNm[2], 0)).toBe(true);
    for (let i = 0; i < 4; i++) {
      expect(Object.is(out.perVaneForceN[i], 0)).toBe(true);
    }

    // 2. 零偏固有损失 3.5%
    const T = 25_000;
    const zeroAngles = new Float64Array([0, 0, 0, 0]);
    vanes.evaluateInPlace(T, zeroAngles, cg, out);
    expect(out.axialThrustN).toBeCloseTo(T * (1 - 0.035), 10);
    expect(out.vaneSideForceBodyN[1]).toBe(0);
    expect(out.vaneSideForceBodyN[2]).toBe(0);

    // 3. 失速角以内（12°）升力型侧力精确等于 k * T * sin(delta)，对称俯仰产生负俯仰力矩
    const pitchAngles = new Float64Array([12 * DEG, 12 * DEG, 0, 0]);
    vanes.evaluateInPlace(T, pitchAngles, cg, out);
    expect(out.anyStalled).toBe(false);
    const expectedSingle = 0.14 * T * Math.sin(12 * DEG);
    expect(Math.abs(out.perVaneForceN[0]! - expectedSingle) / expectedSingle).toBeLessThan(1e-14);
    expect(Math.abs(out.vaneSideForceBodyN[2]! - -2 * expectedSingle) / (2 * expectedSingle)).toBeLessThan(
      1e-14
    );
    // 力臂 dx = -1.92 - (-0.3) = -1.62 m，力 Fz = -2*expectedSingle -> My = -dx * Fz < 0（低头）
    const expectedMy = -(-1.92 - -0.3) * (-2 * expectedSingle);
    expect(Math.abs(out.vaneMomentCgNm[1]! - expectedMy) / Math.abs(expectedMy)).toBeLessThan(1e-14);
    expect(Math.abs(out.vaneMomentCgNm[0]!)).toBeLessThan(1e-12); // 左右对称，滚转力矩为 0

    // 4. 约 20° 失速特性：20° 为峰值，28° 失速后侧力低于 20° 峰值
    const peakAngles = new Float64Array([20 * DEG, 0, 0, 0]);
    const postStallAngles = new Float64Array([28 * DEG, 0, 0, 0]);
    vanes.evaluateInPlace(T, peakAngles, cg, out);
    const fAt20 = out.perVaneForceN[0]!;
    expect(out.anyStalled).toBe(false);
    vanes.evaluateInPlace(T, postStallAngles, cg, out);
    const fAt28 = out.perVaneForceN[0]!;
    expect(out.anyStalled).toBe(true);
    expect(fAt28).toBeLessThan(fAt20);
    expect(fAt28).toBeGreaterThan(0.6 * fAt20);

    // 5. 四舵差动滚转：右舵负偏 (+Z 向下力) + 左舵正偏 (-Z 向上力) => 纯正滚转力矩 (+Mx 右滚)
    const rollAngles = new Float64Array([-10 * DEG, 10 * DEG, 0, 0]);
    vanes.evaluateInPlace(T, rollAngles, cg, out);
    const fRollSingle = 0.14 * T * Math.sin(10 * DEG);
    const expectedMx = 2 * 0.065 * fRollSingle;
    expect(Math.abs(out.vaneMomentCgNm[0]! - expectedMx) / expectedMx).toBeLessThan(1e-14);
    expect(Math.abs(out.vaneMomentCgNm[1]!)).toBeLessThan(1e-12);
    expect(Math.abs(out.vaneMomentCgNm[2]!)).toBeLessThan(1e-12);
  });

  it('hands off rocket jet damping mdot_p & r_e cleanly to SixDofBody', () => {
    const motor = makeDualStageRocket();
    const vanes = new JetVanes(
      createCruciformJetVanesConfig({
        nozzleXM: -1.85,
        vaneXM: -1.92,
        radialArmM: 0.065,
        intrinsicLossFraction: 0.03,
        perVaneLiftGainK: 0.12,
        actuator: { minPos: -0.4, maxPos: 0.4, maxRate: 8, tauSec: 0.01 }
      })
    );
    const Iyy = 45.0;
    const massModel = new MassPropertiesModel({
      airframe: {
        id: 'rocket_test_airframe',
        massKg: 80.0,
        positionM: [-0.2, 0, 0],
        inertia: { ixx: 0.8, iyy: Iyy, izz: 45.0 }
      },
      variableMasses: []
    });
    const body = new SixDofBody(massModel);
    const state = body.createState();
    state[STATE_IDX_OMEGA + 1] = 2.0; // q = 2.0 rad/s

    const deriv = new Float64Array(body.stateDim);
    const rocketRes = createSolidRocketEvalResult();
    const vaneRes = createJetVanesEvaluation(4);
    const propOut = createPropulsionOutput();
    const zeroVanes = new Float64Array(4);

    body.computeDerivative(0, state, deriv, {
      gravityMode: 'zero',
      discreteCtx: undefined,
      evaluator: (_t, _s, mass, _ctx, loads) => {
        motor.evaluateInPlace(
          {
            ignited: true,
            burnElapsedSec: 1.0,
            remainingPropellantKg: 40,
            ambientPressurePa: ISA_P0,
            cgM: mass.cgM
          },
          rocketRes
        );
        vanes.writeCombinedRocketOutput(rocketRes, zeroVanes, mass.cgM, vaneRes, propOut);
        accumulatePropulsionToSixDofLoads(propOut, loads);
      }
    });

    const expectedJetMoment = createVec3();
    computeRocketJetDampingMoment(
      expectedJetMoment,
      11.2,
      motor.nozzleExitPointM,
      createVec3(-0.2, 0, 0),
      createVec3(0, 2.0, 0)
    );
    // 推力沿 +X 穿过质心无俯仰力矩，故 q_dot 完全由射流阻尼贡献：-mdot * dx^2 * q / Iyy
    const expectedQDot = expectedJetMoment[1]! / Iyy;
    expect(Math.abs(deriv[STATE_IDX_OMEGA + 1]! - expectedQDot) / Math.abs(expectedQDot)).toBeLessThan(
      1e-14
    );
    expect(deriv[STATE_IDX_OMEGA + 1]!).toBeLessThan(0);
  });
});
