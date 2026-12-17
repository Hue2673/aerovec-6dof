import { describe, expect, it } from 'vitest';
import {
  accumulatePropulsionToSixDofLoads,
  createPropulsionOutput,
  createTurbofanDiscreteState,
  createTurbofanEvalResult,
  createVec3,
  MassPropertiesModel,
  SixDofBody,
  STATE_IDX_OMEGA,
  STATE_IDX_VEL,
  TurbofanEngine,
  TvcNozzle,
  vec3Cross,
  vec3Sub,
  type TurbofanEngineConfig
} from '../../src/index.js';

const DEG = Math.PI / 180;

function makeTestTurbofanConfig(overrides?: Partial<TurbofanEngineConfig>): TurbofanEngineConfig {
  // 2x2x3 (M, h, PLA) 测试分离总推力与进气质量流量表
  const machGrid = new Float64Array([0.0, 1.2]);
  const altGrid = new Float64Array([0.0, 12000.0]);
  const plaGrid = new Float64Array([0.0, 0.77, 1.0]);

  const grossValues = new Float64Array([
    // M = 0.0, h = 0, 12000
    6_000, 82_000, 130_000,
    2_000, 26_000, 44_000,
    // M = 1.2, h = 0, 12000
    8_000, 110_000, 185_000,
    3_000, 38_000, 72_000
  ]);

  const flowValues = new Float64Array([
    // M = 0.0, h = 0, 12000 (kg/s)
    28, 112, 118,
    10, 40, 42,
    // M = 1.2, h = 0, 12000 (kg/s)
    42, 165, 170,
    16, 62, 65
  ]);

  return {
    id: 'test_turbofan',
    fidelity: 'parametric_open',
    provenance: 'unit_test_synthetic_fixture',
    grossThrustTable: {
      machGrid,
      altitudeGridM: altGrid,
      plaGrid,
      values: grossValues
    },
    airMassFlowTable: {
      machGrid,
      altitudeGridM: altGrid,
      plaGrid,
      values: flowValues
    },
    idleThrustN: 5_000,
    sfcTable: 2.2e-5, // kg/(N*s)
    afterburner: {
      milMaxPla: 0.77,
      ignitePla: 0.82,
      extinguishPla: 0.79,
      ignitionDelaySec: 0.3,
      minSpoolForIgnition: 0.9,
      afterburnerFuelFlowKgS: 2.4
    },
    inletPoint: [3.2, 0.35, 0.42],
    spool: {
      tauAccelIdleSec: 2.8,
      tauAccelHighSec: 0.9,
      tauDecelSec: 1.1,
      maxRatePerSec: 1.2
    },
    rotor: {
      inertiaKgM2: 4.5,
      maxRpm: 12_000,
      idleRpmRatio: 0.55,
      axis: [1, 0, 0],
      spinDir: 1
    },
    ...overrides
  };
}

describe('Phase 2b: TurbofanEngine ram drag, spool/afterburner & rotor gyro/reaction torque', () => {
  it('computes inlet ram drag and moment at alpha = 70° matching hand calculation within < 1e-12', () => {
    const engine = new TurbofanEngine(makeTestTurbofanConfig());
    const discrete = createTurbofanDiscreteState(0.77);
    const result = createTurbofanEvalResult();

    const V = 115.0; // m/s (~Ma 0.34)
    const alpha = 70 * DEG;
    const beta = 8 * DEG;
    const vAir = createVec3(
      V * Math.cos(alpha) * Math.cos(beta),
      V * Math.sin(beta),
      V * Math.sin(alpha) * Math.cos(beta)
    );
    const cg = createVec3(-0.18, 0.02, 0.05);

    engine.evaluateInPlace(
      {
        spoolState: 1.0,
        discrete,
        mach: 0.34,
        altitudeM: 3000,
        airDensityKgM3: 0.90925,
        airspeedBodyMS: vAir,
        cgM: cg
      },
      result
    );

    expect(result.airMassFlowKgS).toBeGreaterThan(50);

    // 手算 F_ram = -mdot_air * v_air 与 M_ram = (r_inlet - r_cg) × F_ram
    const expectedRamF = createVec3(
      -result.airMassFlowKgS * vAir[0]!,
      -result.airMassFlowKgS * vAir[1]!,
      -result.airMassFlowKgS * vAir[2]!
    );
    const arm = createVec3();
    const expectedRamM = createVec3();
    vec3Sub(arm, engine.inletPoint, cg);
    vec3Cross(expectedRamM, arm, expectedRamF);

    const fErr =
      Math.hypot(
        result.ramForceBodyN[0]! - expectedRamF[0]!,
        result.ramForceBodyN[1]! - expectedRamF[1]!,
        result.ramForceBodyN[2]! - expectedRamF[2]!
      ) / Math.hypot(expectedRamF[0]!, expectedRamF[1]!, expectedRamF[2]!);
    const mErr =
      Math.hypot(
        result.ramMomentCgNm[0]! - expectedRamM[0]!,
        result.ramMomentCgNm[1]! - expectedRamM[1]!,
        result.ramMomentCgNm[2]! - expectedRamM[2]!
      ) / Math.hypot(expectedRamM[0]!, expectedRamM[1]!, expectedRamM[2]!);

    expect(fErr).toBeLessThan(1e-12);
    expect(mErr).toBeLessThan(1e-12);
    // 在 alpha = 70° 且进气口在质心前方时，向上冲压法向力应产生显著正抬头力矩 (+My)
    expect(result.ramForceBodyN[2]!).toBeLessThan(-5000);
    expect(result.ramMomentCgNm[1]!).toBeGreaterThan(10_000);
  });

  it('models nonlinear spool lag, high-AoA inlet distortion, and discrete afterburner ignition hysteresis', () => {
    const engine = new TurbofanEngine(
      makeTestTurbofanConfig({
        inletDistortion: {
          alphaStartRad: 25 * DEG,
          alphaFullRad: 70 * DEG,
          maxThrustLossFraction: 0.18,
          maxMassFlowLossFraction: 0.12
        }
      })
    );
    const discrete = createTurbofanDiscreteState(1.0);
    const resLow = createTurbofanEvalResult();
    const resHigh = createTurbofanEvalResult();

    // 1. 非线性 Spool-up：高转速区加速显著快于慢车低转速区（归一化时间常数更小）
    const dLow = engine.computeSpoolDerivative(0.1, discrete); // err=0.9, tau~2.8 -> ~0.32
    const dHigh = engine.computeSpoolDerivative(0.7, discrete); // err=0.3, tau~1.1 -> ~0.27; 比较 tau = err/rate
    const tauEffLow = (1.0 - 0.1) / dLow;
    const tauEffHigh = (1.0 - 0.7) / dHigh;
    expect(tauEffLow).toBeGreaterThan(2.2);
    expect(tauEffHigh).toBeLessThan(1.5);

    // 2. 加力离散点火：未满足延迟前保持军用推力，满足 0.3s 延迟后在步边界点着加力
    engine.updateDiscreteState(discrete, 1.0, 1.0, 0.15, true);
    expect(discrete.afterburnerLit).toBe(false);
    const baseInput = {
      spoolState: 1.0,
      discrete,
      mach: 0.0,
      altitudeM: 0,
      airDensityKgM3: 1.225,
      airspeedBodyMS: createVec3(100, 0, 0),
      cgM: createVec3(0, 0, 0)
    };
    engine.evaluateInPlace(baseInput, resLow);
    expect(resLow.grossThrustN).toBeCloseTo(82_000, 6); // 钳位在军用推力

    engine.updateDiscreteState(discrete, 1.0, 1.0, 0.2, true);
    expect(discrete.afterburnerLit).toBe(true);
    engine.evaluateInPlace(baseInput, resHigh);
    expect(resHigh.grossThrustN).toBeCloseTo(130_000, 6); // 点燃加力
    expect(resHigh.fuelFlowKgS).toBeGreaterThan(resLow.fuelFlowKgS + 2.0);

    // 滞回区间 [0.79, 0.82] 内保持点着，低于 0.79 熄火
    engine.updateDiscreteState(discrete, 0.8, 1.0, 0.05, true);
    expect(discrete.afterburnerLit).toBe(true);
    engine.updateDiscreteState(discrete, 0.75, 1.0, 0.05, true);
    expect(discrete.afterburnerLit).toBe(false);

    // 3. 大迎角畸变：70° 迎角下总推力衰减 18%
    const resDistorted = createTurbofanEvalResult();
    engine.evaluateInPlace(
      {
        ...baseInput,
        airspeedBodyMS: createVec3(100 * Math.cos(70 * DEG), 0, 100 * Math.sin(70 * DEG))
      },
      resDistorted
    );
    expect(resDistorted.inletEfficiency).toBeCloseTo(1 - 0.18, 12);
    expect(resDistorted.grossThrustN).toBeCloseTo(82_000 * 0.82, 6);
  });

  it('produces rotor gyroscopic precession and spool reaction torque strictly obeying FRD right-hand rule in SixDofBody', () => {
    const Ixx = 12_000;
    const Iyy = 75_000;
    const Izz = 85_000;

    const massModel = new MassPropertiesModel({
      airframe: {
        id: 'rotor_test_airframe',
        massKg: 10_000,
        positionM: [0, 0, 0],
        inertia: { ixx: Ixx, iyy: Iyy, izz: Izz }
      },
      variableMasses: []
    });

    const nozzle = new TvcNozzle({
      id: 'zero_arm_nozzle',
      hingePoint: [0, 0, 0],
      nozzleAxes: [],
      kLoss: 0
    });

    for (const spinDir of [1, -1] as const) {
      const engine = new TurbofanEngine(
        makeTestTurbofanConfig({
          inletPoint: [0, 0, 0], // 置零力臂以纯隔离转子陀螺与加速反扭效应
          rotor: {
            inertiaKgM2: 6.0,
            maxRpm: 15_000,
            idleRpmRatio: 0.5,
            axis: [1, 0, 0],
            spinDir
          }
        })
      );

      const body = new SixDofBody<{
        spool: number;
        discrete: ReturnType<typeof createTurbofanDiscreteState>;
      }>(massModel);
      const state = body.createState();
      const deriv = new Float64Array(body.stateDim);
      const evalScratch = createTurbofanEvalResult();
      const propOut = createPropulsionOutput();
      const zeroNozzleAngles = new Float64Array(0);

      // 情况 A：稳态高转速 (spool = 1.0, sDot = 0)，纯抬头角速度 q = +0.8 rad/s
      // 理论：-w_b × H_rotor = -[0, q, 0] × [spinDir*H, 0, 0] = [0, 0, +spinDir*q*H]
      // => r_dot = +spinDir * q * H / Izz
      const discSteady = createTurbofanDiscreteState(0.77);
      state[STATE_IDX_VEL] = 0;
      state[STATE_IDX_OMEGA] = 0;
      state[STATE_IDX_OMEGA + 1] = 0.8; // q > 0
      state[STATE_IDX_OMEGA + 2] = 0;

      body.computeDerivative(0, state, deriv, {
        gravityMode: 'zero',
        discreteCtx: { spool: 1.0, discrete: discSteady },
        evaluator: (_t, _s, mass, ctx, loads) => {
          engine.evaluateWithNozzleInPlace(
            {
              spoolState: ctx.spool,
              discrete: ctx.discrete,
              mach: 0,
              altitudeM: 0,
              airDensityKgM3: 1.225,
              airspeedBodyMS: createVec3(0, 0, 0),
              cgM: mass.cgM
            },
            nozzle,
            zeroNozzleAngles,
            evalScratch,
            propOut
          );
          accumulatePropulsionToSixDofLoads(propOut, loads);
        }
      });

      const expectedH = 6.0 * ((15_000 * 2 * Math.PI) / 60);
      const expectedRDot = (spinDir * 0.8 * expectedH) / Izz;
      expect(Math.abs(deriv[STATE_IDX_OMEGA + 2]! - expectedRDot) / Math.abs(expectedRDot)).toBeLessThan(
        1e-12
      );
      expect(Math.sign(deriv[STATE_IDX_OMEGA + 2]!)).toBe(spinDir);

      // 情况 B：纯右偏角速度 r = +0.6 rad/s
      // 理论：-w_b × H_rotor = -[0, 0, r] × [spinDir*H, 0, 0] = [0, -spinDir*r*H, 0]
      // => q_dot = -spinDir * r * H / Iyy
      state[STATE_IDX_OMEGA + 1] = 0;
      state[STATE_IDX_OMEGA + 2] = 0.6;
      body.computeDerivative(0, state, deriv, {
        gravityMode: 'zero',
        discreteCtx: { spool: 1.0, discrete: discSteady },
        evaluator: (_t, _s, mass, ctx, loads) => {
          engine.evaluateWithNozzleInPlace(
            {
              spoolState: ctx.spool,
              discrete: ctx.discrete,
              mach: 0,
              altitudeM: 0,
              airDensityKgM3: 1.225,
              airspeedBodyMS: createVec3(0, 0, 0),
              cgM: mass.cgM
            },
            nozzle,
            zeroNozzleAngles,
            evalScratch,
            propOut
          );
          accumulatePropulsionToSixDofLoads(propOut, loads);
        }
      });
      const expectedQDot = (-spinDir * 0.6 * expectedH) / Iyy;
      expect(Math.abs(deriv[STATE_IDX_OMEGA + 1]! - expectedQDot) / Math.abs(expectedQDot)).toBeLessThan(
        1e-12
      );
      expect(Math.sign(deriv[STATE_IDX_OMEGA + 1]!)).toBe(-spinDir);

      // 情况 C：机体静止 (w_b = 0)，发动机从 spool = 0.2 向满推力加速 (Omega_dot > 0)
      // 理论：加速反扭 -I_rotor * Omega_dot = [-spinDir * I_rotor * Omega_dot, 0, 0]
      // => p_dot = -spinDir * I_rotor * Omega_dot / Ixx（顺时针加速 -> 机体受左滚反扭）
      state[STATE_IDX_OMEGA + 1] = 0;
      state[STATE_IDX_OMEGA + 2] = 0;
      body.computeDerivative(0, state, deriv, {
        gravityMode: 'zero',
        discreteCtx: { spool: 0.2, discrete: discSteady },
        evaluator: (_t, _s, mass, ctx, loads) => {
          engine.evaluateWithNozzleInPlace(
            {
              spoolState: ctx.spool,
              discrete: ctx.discrete,
              mach: 0,
              altitudeM: 0,
              airDensityKgM3: 1.225,
              airspeedBodyMS: createVec3(0, 0, 0),
              cgM: mass.cgM
            },
            nozzle,
            zeroNozzleAngles,
            evalScratch,
            propOut
          );
          accumulatePropulsionToSixDofLoads(propOut, loads);
        }
      });
      expect(evalScratch.rotorOmegaDotRadS2).toBeGreaterThan(0);
      const expectedPDot = (-spinDir * 6.0 * evalScratch.rotorOmegaDotRadS2) / Ixx;
      expect(Math.abs(deriv[STATE_IDX_OMEGA]! - expectedPDot) / Math.abs(expectedPDot)).toBeLessThan(
        1e-12
      );
      expect(Math.sign(deriv[STATE_IDX_OMEGA]!)).toBe(-spinDir);
    }
  });
});
