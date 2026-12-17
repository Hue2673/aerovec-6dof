import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  buildAirframeTurbofanUnits,
  buildMassModelFromAirframe,
  buildVehiclePhysicsComponents,
  createCruciformJetVanesConfig,
  createJetVanesEvaluation,
  createMassSnapshot,
  createTurbofanDiscreteState,
  createTurbofanEvalResult,
  createVec3,
  DRYDEN_STATE_DIM,
  evaluateDrydenDerivative,
  evaluateDrydenGustBody,
  evaluateGravity,
  evaluateVaneEffectiveSin,
  FixedStepRK4,
  JetVanes,
  MassPropertiesModel,
  quatFromEulerZYX,
  sampleDrydenNoiseZOH,
  SeededPRNG,
  SixDofBody,
  smoothMassFlowCutoff,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VAR_MASS,
  STATE_IDX_VEL
} from '../../src/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const DEG = Math.PI / 180;

function loadJson<T = unknown>(relPath: string): T {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as T;
}

describe('phys-lock-v2 Regression Suite (L1-L5)', () => {
  it('L1. Dryden continuous shaping filter achieves true steady-state RMS matching sigmaU/V/W (no 1/sqrt(pi) attenuation)', () => {
    const cfg = {
      enabled: true,
      sigmaU: 2.5,
      sigmaV: 2.0,
      sigmaW: 1.5,
      lengthU: 100.0,
      lengthV: 100.0,
      lengthW: 100.0,
      vMin: 10.0
    };
    const V = 200.0; // 相关时间 L/V = 0.5 s，600 s 仿真包含 1200 个独立相关时间
    const dt = 0.01;
    const totalSteps = 60_000;
    const burnInSteps = 1_000;

    const state = new Float64Array(DRYDEN_STATE_DIM);
    const noise = createVec3();
    const gust = createVec3();
    const prng = new SeededPRNG(20261217);
    const rk4 = new FixedStepRK4<Float64Array>(DRYDEN_STATE_DIM);

    const derivFn = (_t: number, s: Float64Array, outD: Float64Array, zohN: Float64Array) => {
      evaluateDrydenDerivative(outD, s, zohN, V, cfg);
    };

    let sumU2 = 0;
    let sumV2 = 0;
    let sumW2 = 0;
    let count = 0;

    for (let step = 0; step < totalSteps; step++) {
      sampleDrydenNoiseZOH(noise, prng, dt, true);
      rk4.step(step * dt, dt, state, derivFn, noise);
      if (step >= burnInSteps) {
        evaluateDrydenGustBody(gust, state, V, cfg);
        sumU2 += gust[0]! * gust[0]!;
        sumV2 += gust[1]! * gust[1]!;
        sumW2 += gust[2]! * gust[2]!;
        count++;
      }
    }

    const rmsU = Math.sqrt(sumU2 / count);
    const rmsV = Math.sqrt(sumV2 / count);
    const rmsW = Math.sqrt(sumW2 / count);

    // 修正前 RMS 约为 0.564 * sigma（误差 -43.6%）；修正后在 ±8% 统计容差内精准匹配 sigma
    expect(Math.abs(rmsU - cfg.sigmaU) / cfg.sigmaU).toBeLessThan(0.08);
    expect(Math.abs(rmsV - cfg.sigmaV) / cfg.sigmaV).toBeLessThan(0.08);
    expect(Math.abs(rmsW - cfg.sigmaW) / cfg.sigmaW).toBeLessThan(0.08);
  });

  it('L2. TurbofanEngine modulates partial afterburner fuel flow smoothly over [milMaxPla, maxTablePla]', () => {
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const f110 = loadJson('assets/engines/f110_aven_parametric.json');
    const units = buildAirframeTurbofanUnits(f16Air, { f110_aven_parametric: f110 });
    const eng = units[0]!.engine;
    expect(eng.afterburnerConfig).toBeDefined();
    expect(eng.afterburnerConfig!.milMaxPla).toBe(1.0);

    // f110 plaMap: throttle 0.77 -> PLA 1.0 (MIL), throttle 0.885 -> 部分加力 PLA (1.0 < PLA < 1.25), throttle 1.0 -> PLA 1.25 (满加力)
    expect(eng.mapThrottleToPla(0.77)).toBeCloseTo(1.0, 6);
    const plaHalf = eng.mapThrottleToPla(0.885);
    expect(plaHalf).toBeGreaterThan(1.05);
    expect(plaHalf).toBeLessThan(1.20);
    expect(eng.mapThrottleToPla(1.0)).toBeCloseTo(1.25, 6);

    const evalFuel = (throttle: number, lit: boolean) => {
      const ds = createTurbofanDiscreteState(throttle);
      ds.afterburnerLit = lit;
      const out = createTurbofanEvalResult();
      eng.evaluateInPlace(
        {
          spoolState: 1.0,
          discrete: ds,
          mach: 0.8,
          altitudeM: 3000,
          airDensityKgM3: 0.90925,
          airspeedBodyMS: createVec3(260, 0, 0),
          cgM: createVec3(0, 0, 0)
        },
        out
      );
      return out.fuelFlowKgS;
    };

    const fuelMil = evalFuel(0.77, false);
    const fuelHalfAb = evalFuel(0.885, true);
    const fuelFullAb = evalFuel(1.0, true);

    // 修正前 abSpan=1e-6 会导致 50% 加力直接饱和为满加力耗油；修正后 50% 加力处于军用与满加力中段
    expect(fuelFullAb).toBeGreaterThan(fuelMil + 1.0);
    expect(fuelHalfAb).toBeGreaterThan(fuelMil + 0.3 * (fuelFullAb - fuelMil));
    expect(fuelHalfAb).toBeLessThan(fuelMil + 0.7 * (fuelFullAb - fuelMil));
  });

  it('L3. SixDofBody.computeDerivative applies adaptive 1.5*mdot*dt empty-tank cutoff when stepDtSec is passed by external RK4', () => {
    const massModel = new MassPropertiesModel({
      airframe: {
        id: 'test_body',
        massKg: 50,
        positionM: [0, 0, 0],
        inertia: { ixx: 1, iyy: 10, izz: 10 }
      },
      variableMasses: [
        {
          id: 'prop',
          maxMassKg: 20,
          initialMassKg: 0.05,
          fullPositionM: [0, 0, 0],
          fullInertia: { ixx: 0.1, iyy: 1, izz: 1 },
          emptyCutoffKg: 1e-3
        }
      ]
    });
    const body = new SixDofBody(massModel);
    const state = body.createState();
    const derivNoDt = new Float64Array(body.stateDim);
    const derivWithDt = new Float64Array(body.stateDim);
    const cmdRate = 10.0; // kg/s
    const dt = 0.01; // 1.5 * 10 * 0.01 = 0.15 kg > 0.05 kg

    const evaluator = (
      _t: number,
      _s: Float64Array,
      _m: unknown,
      _ctx: undefined,
      outLoads: { commandedBurnRatesKgS: Float64Array }
    ) => {
      outLoads.commandedBurnRatesKgS[0] = cmdRate;
    };

    body.computeDerivative(0, state, derivNoDt, {
      gravityMode: 'zero',
      discreteCtx: undefined,
      evaluator
    });
    body.computeDerivative(0, state, derivWithDt, {
      gravityMode: 'zero',
      discreteCtx: undefined,
      stepDtSec: dt,
      evaluator
    });

    // 无 stepDtSec 时使用固定 1e-3 截止，0.05kg 未衰减；传入 stepDtSec=0.01 后启用 0.15kg 自适应平滑截止
    expect(derivNoDt[STATE_IDX_VAR_MASS]).toBeCloseTo(-cmdRate, 12);
    const expectedAdaptiveRate = smoothMassFlowCutoff(0.05, cmdRate, 1.5 * cmdRate * dt);
    expect(derivWithDt[STATE_IDX_VAR_MASS]).toBeCloseTo(-expectedAdaptiveRate, 12);
    expect(Math.abs(derivWithDt[STATE_IDX_VAR_MASS]!)).toBeLessThan(cmdRate * 0.5);

    // 外部 RK4 连续积分 10 步至空箱，所有子阶段均不出现负质量
    const rk4 = new FixedStepRK4<undefined>(body.stateDim);
    let minMassSeen = state[STATE_IDX_VAR_MASS]!;
    for (let k = 0; k < 10; k++) {
      rk4.step(k * dt, dt, state, (t, s, outD) => {
        if (s[STATE_IDX_VAR_MASS]! < minMassSeen) minMassSeen = s[STATE_IDX_VAR_MASS]!;
        body.computeDerivative(t, s, outD, {
          gravityMode: 'zero',
          discreteCtx: undefined,
          stepDtSec: dt,
          evaluator
        });
      }, undefined);
    }
    expect(minMassSeen).toBeGreaterThanOrEqual(0);
    expect(state[STATE_IDX_VAR_MASS]!).toBeGreaterThanOrEqual(0);
  });

  it('L4 (Plan A). AssetLoader wires solid rocket propellantSchedule emptyPositionM into MassPropertiesModel CG shift', () => {
    const mrVeh = loadJson('assets/vehicles/generic_mr_glide_vehicle.json');
    const mrMot = loadJson('assets/engines/mr_glide_motor.json');
    const comp = buildVehiclePhysicsComponents(mrVeh, mrMot);

    const propVar = comp.massModel.variableMasses[0]!;
    expect(propVar.fullPositionM).toEqual([-0.3, 0, 0]);
    expect(propVar.emptyPositionM).toEqual([-0.45, 0, 0]);

    const state = new Float64Array(1);
    const snapFull = createMassSnapshot();
    const snapMid = createMassSnapshot();
    const snapLow = createMassSnapshot();

    state[0] = 72.0; // 100% 装药，装药质心 -0.30 m
    comp.massModel.evaluateInPlace(state, 0, snapFull);
    state[0] = 36.0; // 50% 装药，装药质心 -0.375 m
    comp.massModel.evaluateInPlace(state, 0, snapMid);
    state[0] = 7.2; // 10% 装药，装药质心 -0.435 m
    comp.massModel.evaluateInPlace(state, 0, snapLow);

    // 手算 50% 装药时整弹质心：(108 * 0.22 + 36 * (-0.375)) / 144 = 0.07125 m
    // 若未接入 emptyPositionM，则为 (108 * 0.22 + 36 * (-0.30)) / 144 = 0.09 m
    const expectedMidCgX = (108 * 0.22 + 36 * -0.375) / 144;
    expect(snapMid.cgM[0]!).toBeCloseTo(expectedMidCgX, 12);
    expect(snapFull.cgM[0]!).toBeCloseTo((108 * 0.22 + 72 * -0.3) / 180, 12);
    expect(snapLow.cgM[0]!).toBeCloseTo((108 * 0.22 + 7.2 * -0.435) / 115.2, 12);
  });

  it('L5. Lateral gravity-roll coupling (dvDot/dphi = g*cos(theta)) and zero-GC JetVanes post-stall parity', () => {
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const massModel = buildMassModelFromAirframe(f16Air);
    const body = new SixDofBody(massModel);
    const state = body.createState();
    const derivPlus = new Float64Array(body.stateDim);
    const derivMinus = new Float64Array(body.stateDim);

    const altM = 3000;
    const theta = 5 * DEG;
    const epsPhi = 1e-5;
    state[STATE_IDX_POS + 2] = -altM;
    state[STATE_IDX_VEL] = 200;

    // 正确顺序 quatFromEulerZYX(state, phi, theta, 0) 必须产生精确横航向重力滚转耦合 dvDot/dphi = g*cos(theta)
    quatFromEulerZYX(state, epsPhi, theta, 0, STATE_IDX_QUAT);
    body.computeDerivative(0, state, derivPlus, {
      gravityMode: 'inverse_square',
      discreteCtx: undefined,
      evaluator: () => {}
    });
    quatFromEulerZYX(state, -epsPhi, theta, 0, STATE_IDX_QUAT);
    body.computeDerivative(0, state, derivMinus, {
      gravityMode: 'inverse_square',
      discreteCtx: undefined,
      evaluator: () => {}
    });

    const dvDotDphi = (derivPlus[STATE_IDX_VEL + 1]! - derivMinus[STATE_IDX_VEL + 1]!) / (2 * epsPhi);
    const gAtAlt = evaluateGravity(altM, 'inverse_square');
    expect(dvDotDphi).toBeCloseTo(gAtAlt * Math.cos(theta), 6);

    // 验证 JetVanes 零分配内联失速计算与导出函数 evaluateVaneEffectiveSin 逐位一致
    const vanes = new JetVanes(
      createCruciformJetVanesConfig({
        nozzleXM: -1.5,
        vaneXM: -1.55,
        radialArmM: 0.06,
        intrinsicLossFraction: 0.035,
        perVaneLiftGainK: 0.14,
        stallAngleRad: 20 * DEG,
        actuator: { minPos: -30 * DEG, maxPos: 30 * DEG, maxRate: 8, tauSec: 0.012 }
      })
    );
    const out = createJetVanesEvaluation(4);
    const deltaStall = 28 * DEG;
    vanes.evaluateInPlace(20_000, new Float64Array([deltaStall, 0, 0, 0]), createVec3(), out);
    const ref = evaluateVaneEffectiveSin(deltaStall, 20 * DEG, 0.65);
    expect(out.anyStalled).toBe(ref.stalled);
    expect(out.perVaneForceN[0]!).toBeCloseTo(0.14 * 20_000 * ref.effectiveSin, 12);
  });
});
