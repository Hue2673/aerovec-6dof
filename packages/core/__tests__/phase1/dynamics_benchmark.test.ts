import { describe, expect, it } from 'vitest';
import {
  ATMOS_02_INITIAL_RATES_RAD_S,
  createVec3,
  DZHANIBEKOV_INITIAL_RATES_RAD_S,
  ISA_EARTH_RADIUS_M,
  ISA_G0,
  MassPropertiesModel,
  mat3MulVec,
  NASA_BRICK_MASS_CONFIG,
  NASA_SPHERE_MASS_CONFIG,
  quatRotateBodyToNed,
  SixDofBody,
  STATE_IDX_OMEGA,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VAR_MASS,
  STATE_IDX_VEL,
  vec3Dot,
  vec3Norm,
  vec3Set
} from '../../src/index.js';

function computeRotationalInvariants(
  body: SixDofBody<unknown>,
  state: Float64Array
): { kineticEnergy: number; angularMomentumNed: Float64Array; angularMomentumNorm: number } {
  const mass = body.evaluateMass(state);
  const iOmega = createVec3();
  const hNed = createVec3();
  mat3MulVec(iOmega, mass.inertia, state, 0, 0, STATE_IDX_OMEGA);
  const kineticEnergy = 0.5 * vec3Dot(state, iOmega, STATE_IDX_OMEGA, 0);
  quatRotateBodyToNed(hNed, state, iOmega, 0, STATE_IDX_QUAT, 0);
  return {
    kineticEnergy,
    angularMomentumNed: hNed,
    angularMomentumNorm: vec3Norm(hNed)
  };
}

describe('Phase 1 - NASA/TM-2015-218675 Benchmarks, Dzhanibekov Flip & Jet Damping Closed-Form', () => {
  it('NASA/TM-2015-218675 Atmos_01 (Flat-Earth Compatible): dragless sphere ballistic trajectory & energy conservation', () => {
    // 1. 平地球常量重力模式：精确抛物线闭式解校验
    const sphereModel = new MassPropertiesModel(NASA_SPHERE_MASS_CONFIG);
    const body = new SixDofBody(sphereModel);
    const state = body.createState();

    const h0 = 9144.0; // 30,000 ft in meters
    const u0 = 150.0;
    const v0 = -40.0;
    const w0 = -80.0; // 初始向上分量（NED 中 -D 为向上）
    state[STATE_IDX_POS + 2] = -h0;
    state[STATE_IDX_VEL] = u0;
    state[STATE_IDX_VEL + 1] = v0;
    state[STATE_IDX_VEL + 2] = w0;

    const dt = 0.005; // 200 Hz
    const steps = 4000; // 20 s
    let t = 0;
    for (let i = 0; i < steps; i++) {
      t = body.step(t, dt, state, {
        gravityMode: 'constant',
        discreteCtx: undefined,
        evaluator: () => {}
      });
    }

    const expectedN = u0 * t;
    const expectedE = v0 * t;
    const expectedD = -h0 + w0 * t + 0.5 * ISA_G0 * t * t;
    const expectedW = w0 + ISA_G0 * t;

    expect(Math.abs(state[STATE_IDX_POS]! - expectedN)).toBeLessThan(1e-9);
    expect(Math.abs(state[STATE_IDX_POS + 1]! - expectedE)).toBeLessThan(1e-9);
    expect(Math.abs(state[STATE_IDX_POS + 2]! - expectedD)).toBeLessThan(1e-9);
    expect(Math.abs(state[STATE_IDX_VEL + 2]! - expectedW)).toBeLessThan(1e-11);

    // 2. 平地球平方反比重力模式：机械能 E = 0.5*v^2 - g0*Re^2/(Re+h) 守恒校验
    const stateInv = body.createState();
    stateInv[STATE_IDX_POS + 2] = -h0;
    stateInv[STATE_IDX_VEL] = 250.0;
    stateInv[STATE_IDX_VEL + 2] = -100.0;

    const specificEnergy = (st: Float64Array): number => {
      const h = -st[STATE_IDX_POS + 2]!;
      const vSq =
        st[STATE_IDX_VEL]! ** 2 +
        st[STATE_IDX_VEL + 1]! ** 2 +
        st[STATE_IDX_VEL + 2]! ** 2;
      return 0.5 * vSq - (ISA_G0 * ISA_EARTH_RADIUS_M * ISA_EARTH_RADIUS_M) / (ISA_EARTH_RADIUS_M + h);
    };

    const e0 = specificEnergy(stateInv);
    let tInv = 0;
    for (let i = 0; i < 4000; i++) {
      tInv = body.step(tInv, dt, stateInv, {
        gravityMode: 'inverse_square',
        discreteCtx: undefined,
        evaluator: () => {}
      });
    }
    const e1 = specificEnergy(stateInv);
    expect(Math.abs(e1 - e0) / Math.abs(e0)).toBeLessThan(1e-12);
  });

  it('NASA/TM-2015-218675 Atmos_02: tumbling U.S. Standard Face Brick conserves energy, angular momentum and matches fine-step reference', () => {
    const brickModel = new MassPropertiesModel(NASA_BRICK_MASS_CONFIG);
    const bodyCoarse = new SixDofBody(brickModel);
    const bodyFine = new SixDofBody(brickModel);

    const stateCoarse = bodyCoarse.createState();
    const stateFine = bodyFine.createState();

    for (const st of [stateCoarse, stateFine]) {
      st[STATE_IDX_POS + 2] = -9144.0;
      st[STATE_IDX_OMEGA] = ATMOS_02_INITIAL_RATES_RAD_S[0];
      st[STATE_IDX_OMEGA + 1] = ATMOS_02_INITIAL_RATES_RAD_S[1];
      st[STATE_IDX_OMEGA + 2] = ATMOS_02_INITIAL_RATES_RAD_S[2];
    }

    const inv0 = computeRotationalInvariants(bodyCoarse, stateCoarse);

    const dtCoarse = 0.0025; // 400 Hz
    const dtFine = 0.00025; // 4000 Hz reference
    const totalSec = 30.0;
    const coarseSteps = Math.round(totalSec / dtCoarse);

    let maxEnergyDriftRel = 0;
    let maxAngMomVecDriftRel = 0;
    let maxOmegaErrAgainstFine = 0;

    let tC = 0;
    let tF = 0;
    for (let i = 0; i < coarseSteps; i++) {
      tC = bodyCoarse.step(tC, dtCoarse, stateCoarse, {
        gravityMode: 'inverse_square',
        discreteCtx: undefined,
        evaluator: () => {}
      });
      for (let sub = 0; sub < 10; sub++) {
        tF = bodyFine.step(tF, dtFine, stateFine, {
          gravityMode: 'inverse_square',
          discreteCtx: undefined,
          evaluator: () => {}
        });
      }

      if ((i + 1) % 200 === 0) {
        const inv = computeRotationalInvariants(bodyCoarse, stateCoarse);
        const eDrift = Math.abs(inv.kineticEnergy - inv0.kineticEnergy) / inv0.kineticEnergy;
        if (eDrift > maxEnergyDriftRel) maxEnergyDriftRel = eDrift;

        const dhx = inv.angularMomentumNed[0]! - inv0.angularMomentumNed[0]!;
        const dhy = inv.angularMomentumNed[1]! - inv0.angularMomentumNed[1]!;
        const dhz = inv.angularMomentumNed[2]! - inv0.angularMomentumNed[2]!;
        const hDrift = Math.sqrt(dhx * dhx + dhy * dhy + dhz * dhz) / inv0.angularMomentumNorm;
        if (hDrift > maxAngMomVecDriftRel) maxAngMomVecDriftRel = hDrift;

        const errW = Math.hypot(
          stateCoarse[STATE_IDX_OMEGA]! - stateFine[STATE_IDX_OMEGA]!,
          stateCoarse[STATE_IDX_OMEGA + 1]! - stateFine[STATE_IDX_OMEGA + 1]!,
          stateCoarse[STATE_IDX_OMEGA + 2]! - stateFine[STATE_IDX_OMEGA + 2]!
        );
        if (errW > maxOmegaErrAgainstFine) maxOmegaErrAgainstFine = errW;
      }
    }

    expect(maxEnergyDriftRel).toBeLessThan(1e-10);
    expect(maxAngMomVecDriftRel).toBeLessThan(1e-10);
    expect(maxOmegaErrAgainstFine).toBeLessThan(1e-10);
  });

  it('exhibits Dzhanibekov intermediate-axis flips on NASA Face Brick with strict RK4 O(dt^4) conservation', () => {
    const runFlip = (dt: number) => {
      const brickModel = new MassPropertiesModel(NASA_BRICK_MASS_CONFIG);
      const body = new SixDofBody(brickModel);
      const state = body.createState();
      state[STATE_IDX_OMEGA] = DZHANIBEKOV_INITIAL_RATES_RAD_S[0];
      state[STATE_IDX_OMEGA + 1] = DZHANIBEKOV_INITIAL_RATES_RAD_S[1];
      state[STATE_IDX_OMEGA + 2] = DZHANIBEKOV_INITIAL_RATES_RAD_S[2];

      const inv0 = computeRotationalInvariants(body, state);
      const steps = Math.round(10.0 / dt);
      let t = 0;
      let signFlips = 0;
      let prevSign = Math.sign(state[STATE_IDX_OMEGA + 1]!);
      let minQ = Infinity;
      let maxQ = -Infinity;
      let maxEnergyDriftRel = 0;
      let maxHNormDriftRel = 0;
      let maxHVecDriftRel = 0;

      for (let i = 0; i < steps; i++) {
        t = body.step(t, dt, state, {
          gravityMode: 'zero',
          discreteCtx: undefined,
          evaluator: () => {}
        });

        const qRate = state[STATE_IDX_OMEGA + 1]!;
        if (qRate < minQ) minQ = qRate;
        if (qRate > maxQ) maxQ = qRate;

        const curSign = Math.sign(qRate);
        if (curSign !== 0 && prevSign !== 0 && curSign !== prevSign) {
          signFlips++;
          prevSign = curSign;
        }

        if ((i + 1) % 40 === 0) {
          const inv = computeRotationalInvariants(body, state);
          const eDrift = Math.abs(inv.kineticEnergy - inv0.kineticEnergy) / inv0.kineticEnergy;
          if (eDrift > maxEnergyDriftRel) maxEnergyDriftRel = eDrift;

          const hNormDrift =
            Math.abs(inv.angularMomentumNorm - inv0.angularMomentumNorm) / inv0.angularMomentumNorm;
          if (hNormDrift > maxHNormDriftRel) maxHNormDriftRel = hNormDrift;

          const dh = Math.hypot(
            inv.angularMomentumNed[0]! - inv0.angularMomentumNed[0]!,
            inv.angularMomentumNed[1]! - inv0.angularMomentumNed[1]!,
            inv.angularMomentumNed[2]! - inv0.angularMomentumNed[2]!
          ) / inv0.angularMomentumNorm;
          if (dh > maxHVecDriftRel) maxHVecDriftRel = dh;
        }
      }

      return { signFlips, minQ, maxQ, maxEnergyDriftRel, maxHNormDriftRel, maxHVecDriftRel };
    };

    const r400 = runFlip(0.0025);
    const r800 = runFlip(0.00125);

    // 必须发生完整的周期性 180° 翻转（正负交替至少 4 次，峰值逼近 ±10 rad/s）
    expect(r400.signFlips).toBeGreaterThanOrEqual(4);
    expect(r400.minQ).toBeLessThan(-9.5);
    expect(r400.maxQ).toBeGreaterThan(9.5);
    expect(r400.maxEnergyDriftRel).toBeLessThan(1e-9);
    expect(r400.maxHNormDriftRel).toBeLessThan(1e-9);
    expect(r400.maxHVecDriftRel).toBeLessThan(1e-8);

    // 步长减半至 800Hz 时验证 RK4 严格 4 阶收敛（理论比值 2^4 = 16）
    expect(r800.maxHVecDriftRel).toBeLessThan(1e-9);
    const orderRatio = r400.maxHVecDriftRel / r800.maxHVecDriftRel;
    expect(orderRatio).toBeGreaterThan(14.0);
    expect(orderRatio).toBeLessThan(18.0);
  });

  it('conserves energy & angular momentum for torque-free tumbling body with non-zero I_xz', () => {
    const coupledModel = new MassPropertiesModel({
      airframe: {
        id: 'asymmetric_ixz_body',
        massKg: 1000,
        positionM: [0, 0, 0],
        inertia: { ixx: 1200, iyy: 4500, izz: 5200, ixz: 620 }
      },
      variableMasses: []
    });
    const body = new SixDofBody(coupledModel);
    const state = body.createState();
    state[STATE_IDX_OMEGA] = 1.8;
    state[STATE_IDX_OMEGA + 1] = -0.9;
    state[STATE_IDX_OMEGA + 2] = 1.2;

    const inv0 = computeRotationalInvariants(body, state);
    let t = 0;
    for (let i = 0; i < 4000; i++) {
      t = body.step(t, 0.0025, state, {
        gravityMode: 'zero',
        discreteCtx: undefined,
        evaluator: () => {}
      });
    }
    const inv1 = computeRotationalInvariants(body, state);
    expect(Math.abs(inv1.kineticEnergy - inv0.kineticEnergy) / inv0.kineticEnergy).toBeLessThan(1e-10);
    const dh = Math.hypot(
      inv1.angularMomentumNed[0]! - inv0.angularMomentumNed[0]!,
      inv1.angularMomentumNed[1]! - inv0.angularMomentumNed[1]!,
      inv1.angularMomentumNed[2]! - inv0.angularMomentumNed[2]!
    ) / inv0.angularMomentumNorm;
    expect(dh).toBeLessThan(1e-10);
  });

  it('matches analytical closed-form pitch-rate decay for rocket jet damping (< 1e-6)', () => {
    // 场景 A：恒定质量流量 mdot_p、恒定惯量与力臂 -> q(t) = q0 * exp(-(mdot * l^2 / Iyy) * t)
    const iyyConst = 80.0;
    const leverL = 2.0;
    const mdot = 12.0;
    const q0 = 2.5;

    const constModel = new MassPropertiesModel({
      airframe: {
        id: 'jet_damp_const_inertia',
        massKg: 120,
        positionM: [0, 0, 0],
        inertia: { ixx: 5, iyy: iyyConst, izz: iyyConst }
      },
      variableMasses: []
    });
    const bodyA = new SixDofBody(constModel);
    const stateA = bodyA.createState();
    stateA[STATE_IDX_OMEGA + 1] = q0;

    const dt = 0.0025; // 400 Hz
    let tA = 0;
    let maxRelErrA = 0;
    for (let i = 0; i < 1600; i++) {
      tA = bodyA.step(tA, dt, stateA, {
        gravityMode: 'zero',
        discreteCtx: undefined,
        evaluator: (_t, _st, _mass, _ctx, outLoads) => {
          vec3Set(outLoads.jetExitPointM, -leverL, 0, 0);
          outLoads.jetMassFlowRateKgS = mdot;
        }
      });
      const qExact = q0 * Math.exp((-(mdot * leverL * leverL) / iyyConst) * tA);
      const relErr = Math.abs(stateA[STATE_IDX_OMEGA + 1]! - qExact) / Math.abs(qExact);
      if (relErr > maxRelErrA) maxRelErrA = relErr;
    }
    expect(maxRelErrA).toBeLessThan(1e-6);

    // 场景 B：变质量/变惯量 Thomson 射流阻尼闭式解（装药质心与骨架重合，Iyy(t) = I0 - c * t）
    // dq/dt = -(mdot * l^2 / (I0 - c * t)) * q => q(t) = q0 * ((I0 - c * t) / I0)^(mdot * l^2 / c)
    const mProp0 = 40.0;
    const iyyPropFull = 20.0;
    const iyyAirframe = 60.0;
    const I0 = iyyAirframe + iyyPropFull; // 80.0
    const mdotB = 8.0;
    const cRate = (mdotB / mProp0) * iyyPropFull; // 4.0 kg*m^2/s

    const varModel = new MassPropertiesModel({
      airframe: {
        id: 'jet_damp_var_inertia',
        massKg: 100,
        positionM: [0, 0, 0],
        inertia: { ixx: 4, iyy: iyyAirframe, izz: iyyAirframe }
      },
      variableMasses: [
        {
          id: 'motor_grain',
          maxMassKg: mProp0,
          initialMassKg: mProp0,
          fullPositionM: [0, 0, 0],
          fullInertia: { ixx: 1, iyy: iyyPropFull, izz: iyyPropFull },
          emptyCutoffKg: 0.01
        }
      ]
    });
    const bodyB = new SixDofBody(varModel);
    const stateB = bodyB.createState();
    stateB[STATE_IDX_OMEGA + 1] = q0;

    let tB = 0;
    let maxRelErrB = 0;
    // 燃烧 3 秒（剩余装药 16 kg，远离空箱截止）
    for (let i = 0; i < 1200; i++) {
      tB = bodyB.step(tB, dt, stateB, {
        gravityMode: 'zero',
        discreteCtx: undefined,
        evaluator: (_t, _st, _mass, _ctx, outLoads) => {
          vec3Set(outLoads.jetExitPointM, -leverL, 0, 0);
          outLoads.jetMassFlowRateKgS = mdotB;
          outLoads.commandedBurnRatesKgS[0] = mdotB;
        }
      });
      const qExact = q0 * Math.pow((I0 - cRate * tB) / I0, (mdotB * leverL * leverL) / cRate);
      const relErr = Math.abs(stateB[STATE_IDX_OMEGA + 1]! - qExact) / Math.abs(qExact);
      if (relErr > maxRelErrB) maxRelErrB = relErr;
    }
    expect(stateB[STATE_IDX_VAR_MASS]!).toBeCloseTo(mProp0 - mdotB * tB, 10);
    expect(maxRelErrB).toBeLessThan(1e-6);
  });

  it('verifies rotor gyroscopic precession and spool-up reaction torque signs in FRD right-hand rule', () => {
    const model = new MassPropertiesModel({
      airframe: {
        id: 'rotor_sign_test',
        massKg: 1000,
        positionM: [0, 0, 0],
        inertia: { ixx: 1000, iyy: 2000, izz: 2000 }
      },
      variableMasses: []
    });
    const body = new SixDofBody(model);
    const state = body.createState();
    const deriv = new Float64Array(body.stateDim);

    // 1. 转子沿 +X 轴正向旋转（H_rotor = [+100, 0, 0]），机身抬头（q = +1 rad/s）：
    //    -w × H = -([0, 1, 0] × [100, 0, 0]) = -[0, 0, -100] = [0, 0, +100] -> 正偏航角加速度 r_dot > 0
    state[STATE_IDX_OMEGA + 1] = 1.0;
    body.computeDerivative(0, state, deriv, {
      gravityMode: 'zero',
      discreteCtx: undefined,
      evaluator: (_t, _st, _mass, _ctx, outLoads) => {
        vec3Set(outLoads.rotorAngularMomentumNms, 100, 0, 0);
        // 转子正向加速（+X 方向）：反扭矩为 -I_rotor * Omega_dot -> 负滚转角加速度 p_dot < 0
        vec3Set(outLoads.rotorAccelTorqueNm, 50, 0, 0);
      }
    });

    expect(deriv[STATE_IDX_OMEGA]!).toBeCloseTo(-50 / 1000, 12);
    expect(deriv[STATE_IDX_OMEGA + 1]!).toBeCloseTo(0, 12);
    expect(deriv[STATE_IDX_OMEGA + 2]!).toBeCloseTo(100 / 2000, 12);
  });
});
