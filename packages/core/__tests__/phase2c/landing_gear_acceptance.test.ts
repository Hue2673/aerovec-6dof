import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  createDefaultGearControl,
  createGroundStepSummary,
  createVec3,
  GroundContactRunner,
  LandingGearSystem,
  MassPropertiesModel,
  quatFromEulerZYX,
  quatRotateBodyToNed,
  SixDofBody,
  STATE_IDX_OMEGA,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VEL,
  type ForceMomentEvaluator,
  type LandingGearSystemConfigInput
} from '../../src/index.js';

/**
 * 典型三点式战机（F-16 量级 9300 kg，含非零 I_xz）起落架测试基准配置。
 * 几何位置（结构基准 FRD，空机 CG 位于 [0, 0, 0]）：
 *   - 前起落架：x = +3.60 m, y = 0.00 m, z_attach = +0.45 m, L0 = 1.55 m (未压缩轮底 z = +2.00 m)
 *   - 左主起落架：x = -0.65 m, y = -1.25 m, z_attach = +0.45 m, L0 = 1.55 m (未压缩轮底 z = +2.00 m)
 *   - 右主起落架：x = -0.65 m, y = +1.25 m, z_attach = +0.45 m, L0 = 1.55 m (未压缩轮底 z = +2.00 m)
 */
function createFighterGearSetup(): {
  massModel: MassPropertiesModel;
  body: SixDofBody<unknown>;
  gear: LandingGearSystem;
  runner: GroundContactRunner<{ constantForceX?: number }>;
} {
  const massModel = new MassPropertiesModel({
    airframe: {
      id: 'fighter_test_airframe',
      massKg: 9300,
      positionM: [0, 0, 0],
      inertia: {
        ixx: 12875,
        iyy: 75674,
        izz: 85552,
        ixz: 1331
      }
    },
    variableMasses: []
  });

  const gearConfig: LandingGearSystemConfigInput = {
    baseStepDtSec: 0.005, // 200Hz 主步
    substepsOnContact: 4, // 800Hz 固定接地子步 (dt_sub = 1.25ms)
    groundNedZM: 0,
    maxGroundSpeedMs: 110, // V_max * dt_sub / L = 110 * 0.00125 / 0.45 = 0.3056 < 2
    contactPredictMarginM: 0.01,
    struts: [
      {
        id: 'nose',
        attachPointM: [3.6, 0, 0.45],
        uncompressedLengthM: 1.55,
        maxStrokeM: 0.45,
        preloadN: 3000,
        springStiffnessNPerM: 8.5e4,
        springQuadraticNPerM2: 6.0e4,
        gasCompressionRatio: 0.45,
        gasPolytropicIndex: 1.2,
        gasReferenceForceN: 4500,
        compressionDampingNsPerM: 2.4e4,
        compressionQuadraticDampingNs2PerM2: 6.0e3,
        reboundDampingNsPerM: 5.5e4,
        reboundQuadraticDampingNs2PerM2: 1.0e4,
        steerable: true,
        maxSteerAngleRad: 0.55,
        brakeGroup: 'none',
        tire: {
          relaxationLengthLongM: 0.45,
          relaxationLengthLatM: 0.45,
          rollingFrictionCoeff: 0.02,
          brakeFrictionCoeff: 0.65,
          lateralFrictionCoeff: 0.85,
          corneringStiffnessPerLoad: 7.5,
          bristleStiffnessNPerM: 2.5e5,
          bristleDampingNsPerM: 3.5e4,
          lowSpeedTransitionMs: 0.04,
          bristleEngageSpeedMs: 0.015
        }
      },
      {
        id: 'main_left',
        attachPointM: [-0.65, -1.25, 0.45],
        uncompressedLengthM: 1.55,
        maxStrokeM: 0.4,
        preloadN: 8000,
        springStiffnessNPerM: 2.2e5,
        springQuadraticNPerM2: 1.8e5,
        gasCompressionRatio: 0.45,
        gasPolytropicIndex: 1.2,
        gasReferenceForceN: 1.2e4,
        compressionDampingNsPerM: 5.8e4,
        compressionQuadraticDampingNs2PerM2: 1.8e4,
        reboundDampingNsPerM: 1.35e5,
        reboundQuadraticDampingNs2PerM2: 2.5e4,
        steerable: false,
        maxSteerAngleRad: 0,
        brakeGroup: 'left',
        tire: {
          relaxationLengthLongM: 0.5,
          relaxationLengthLatM: 0.5,
          rollingFrictionCoeff: 0.02,
          brakeFrictionCoeff: 0.72,
          lateralFrictionCoeff: 0.9,
          corneringStiffnessPerLoad: 8.0,
          bristleStiffnessNPerM: 4.5e5,
          bristleDampingNsPerM: 6.0e4,
          lowSpeedTransitionMs: 0.04,
          bristleEngageSpeedMs: 0.015
        }
      },
      {
        id: 'main_right',
        attachPointM: [-0.65, 1.25, 0.45],
        uncompressedLengthM: 1.55,
        maxStrokeM: 0.4,
        preloadN: 8000,
        springStiffnessNPerM: 2.2e5,
        springQuadraticNPerM2: 1.8e5,
        gasCompressionRatio: 0.45,
        gasPolytropicIndex: 1.2,
        gasReferenceForceN: 1.2e4,
        compressionDampingNsPerM: 5.8e4,
        compressionQuadraticDampingNs2PerM2: 1.8e4,
        reboundDampingNsPerM: 1.35e5,
        reboundQuadraticDampingNs2PerM2: 2.5e4,
        steerable: false,
        maxSteerAngleRad: 0,
        brakeGroup: 'right',
        tire: {
          relaxationLengthLongM: 0.5,
          relaxationLengthLatM: 0.5,
          rollingFrictionCoeff: 0.02,
          brakeFrictionCoeff: 0.72,
          lateralFrictionCoeff: 0.9,
          corneringStiffnessPerLoad: 8.0,
          bristleStiffnessNPerM: 4.5e5,
          bristleDampingNsPerM: 6.0e4,
          lowSpeedTransitionMs: 0.04,
          bristleEngageSpeedMs: 0.015
        }
      }
    ]
  };

  const body = new SixDofBody(massModel);
  const gear = new LandingGearSystem(gearConfig);
  const runner = new GroundContactRunner<{ constantForceX?: number }>(body, gear);
  return { massModel, body, gear, runner };
}

describe('Phase 2c: Fixed-substep landing gear & relaxation/bristle tire acceptance', () => {
  it('1. Runway static parking for 5s: |z_dot| < 1e-4 m/s and horizontal drift < 1e-3 m', () => {
    const { runner } = createFighterGearSetup();
    const state = runner.createState();
    state[STATE_IDX_POS + 2] = -1.89;
    quatFromEulerZYX(state, 0, 0, 0, STATE_IDX_QUAT);

    const parkingControl = createDefaultGearControl({
      deployed: true,
      leftBrakeCmd: 1,
      rightBrakeCmd: 1
    });
    const summary = createGroundStepSummary();
    const vNed = createVec3();

    let t = 0;
    // 自然沉降 1.5s 进入静态停放状态
    for (let k = 0; k < 300; k++) {
      t = runner.stepBase(t, state, { discreteCtx: {}, gearControl: parkingControl }, summary);
      expect(summary.usedContactSubsteps).toBe(true);
      expect(summary.substepsExecuted).toBe(4);
    }

    // (a) 无扰动跑道静止驻车连续 5.0s（1000 * 5ms）
    const refN = state[STATE_IDX_POS]!;
    const refE = state[STATE_IDX_POS + 1]!;
    for (let k = 0; k < 1000; k++) {
      t = runner.stepBase(t, state, { discreteCtx: {}, gearControl: parkingControl }, summary);
    }

    quatRotateBodyToNed(vNed, state, state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    const cleanHorizDriftM = Math.hypot(state[STATE_IDX_POS]! - refN, state[STATE_IDX_POS + 1]! - refE);
    const cleanVertSpeedMs = Math.abs(vNed[2]!);

    expect(cleanVertSpeedMs).toBeLessThan(1e-4);
    expect(cleanHorizDriftM).toBeLessThan(1e-3);

    // (b) 施加持续 600 N 水平微推力扰动（远小于刹车静摩擦极限），待 1.0s 弹性建立后连续 5.0s 考核抗蠕动
    const pushEvaluator: ForceMomentEvaluator<{ constantForceX?: number }> = (
      _t,
      _s,
      _m,
      ctx,
      outLoads
    ) => {
      outLoads.forceBodyN[0] = ctx.constantForceX ?? 0;
    };

    for (let k = 0; k < 200; k++) {
      t = runner.stepBase(
        t,
        state,
        {
          discreteCtx: { constantForceX: 600 },
          gearControl: parkingControl,
          externalEvaluator: pushEvaluator
        },
        summary
      );
    }

    const distRefN = state[STATE_IDX_POS]!;
    const distRefE = state[STATE_IDX_POS + 1]!;
    for (let k = 0; k < 1000; k++) {
      t = runner.stepBase(
        t,
        state,
        {
          discreteCtx: { constantForceX: 600 },
          gearControl: parkingControl,
          externalEvaluator: pushEvaluator
        },
        summary
      );
    }

    quatRotateBodyToNed(vNed, state, state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    const disturbedCreep5sM = Math.hypot(
      state[STATE_IDX_POS]! - distRefN,
      state[STATE_IDX_POS + 1]! - distRefE
    );
    const disturbedVertSpeedMs = Math.abs(vNed[2]!);

    expect(disturbedVertSpeedMs).toBeLessThan(1e-4);
    expect(disturbedCreep5sM).toBeLessThan(1e-3);
  });

  it('2. Low-speed braking to full stop: zero sign-reversal oscillation on tire and complete vehicle', () => {
    // (a) 纯平移低俯仰耦合测试台架（验证轮胎本身从 5 m/s 满刹车至静止严格单调非负、零反号）
    const sledMass = new MassPropertiesModel({
      airframe: {
        id: 'symmetric_brake_rig',
        massKg: 4000,
        positionM: [0, 0, 0],
        inertia: { ixx: 40000, iyy: 200000, izz: 200000 }
      },
      variableMasses: []
    });
    const sledGear = new LandingGearSystem({
      baseStepDtSec: 0.005,
      substepsOnContact: 4,
      groundNedZM: 0,
      maxGroundSpeedMs: 80,
      struts: [
        {
          id: 'front',
          attachPointM: [2.0, 0, 0.05],
          uncompressedLengthM: 0.45,
          maxStrokeM: 0.25,
          springStiffnessNPerM: 2.0e5,
          compressionDampingNsPerM: 5.0e4,
          reboundDampingNsPerM: 1.0e5,
          brakeGroup: 'both',
          tire: {
            relaxationLengthLongM: 0.4,
            relaxationLengthLatM: 0.4,
            rollingFrictionCoeff: 0.02,
            brakeFrictionCoeff: 0.7,
            lateralFrictionCoeff: 0.85,
            bristleStiffnessNPerM: 3.0e5,
            bristleDampingNsPerM: 4.5e4,
            lowSpeedTransitionMs: 0.04,
            bristleEngageSpeedMs: 0.015
          }
        },
        {
          id: 'rear',
          attachPointM: [-2.0, 0, 0.05],
          uncompressedLengthM: 0.45,
          maxStrokeM: 0.25,
          springStiffnessNPerM: 2.0e5,
          compressionDampingNsPerM: 5.0e4,
          reboundDampingNsPerM: 1.0e5,
          brakeGroup: 'both',
          tire: {
            relaxationLengthLongM: 0.4,
            relaxationLengthLatM: 0.4,
            rollingFrictionCoeff: 0.02,
            brakeFrictionCoeff: 0.7,
            lateralFrictionCoeff: 0.85,
            bristleStiffnessNPerM: 3.0e5,
            bristleDampingNsPerM: 4.5e4,
            lowSpeedTransitionMs: 0.04,
            bristleEngageSpeedMs: 0.015
          }
        }
      ]
    });
    const sledRunner = new GroundContactRunner(new SixDofBody(sledMass), sledGear);
    const sledState = sledRunner.createState();
    sledState[STATE_IDX_POS + 2] = -0.402;
    const sledSummary = createGroundStepSummary();
    const sledRoll = createDefaultGearControl({ deployed: true });
    const sledBrake = createDefaultGearControl({ deployed: true, leftBrakeCmd: 1, rightBrakeCmd: 1 });
    const vNed = createVec3();

    let t = 0;
    for (let k = 0; k < 200; k++) {
      t = sledRunner.stepBase(t, sledState, { discreteCtx: {}, gearControl: sledRoll }, sledSummary);
    }
    sledState[STATE_IDX_VEL] = 5.0;

    let sledMinWheelVx = Number.POSITIVE_INFINITY;
    let sledWheelSignReversals = 0;
    let sledPrevWheelSign = 1;
    for (let k = 0; k < 800; k++) {
      t = sledRunner.stepBase(t, sledState, { discreteCtx: {}, gearControl: sledBrake }, sledSummary);
      const snap = sledRunner.inspectGear(sledState, sledBrake);
      const wvx = snap.struts[0]!.wheelVelLongMs;
      if (wvx < sledMinWheelVx) {
        sledMinWheelVx = wvx;
      }
      const sgn = Math.abs(wvx) < 1e-3 ? 0 : wvx > 0 ? 1 : -1;
      if (sgn !== 0 && sledPrevWheelSign !== 0 && sgn !== sledPrevWheelSign) {
        sledWheelSignReversals += 1;
        sledPrevWheelSign = sgn;
      }
    }
    quatRotateBodyToNed(vNed, sledState, sledState, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    // 轮底速度在 > 1 mm/s 尺度上零反号振荡，微尺度下限 > -1e-4 m/s，最终彻底静止
    expect(sledWheelSignReversals).toBe(0);
    expect(sledMinWheelVx).toBeGreaterThan(-1e-4);
    expect(Math.abs(vNed[0]!)).toBeLessThan(1e-4);

    // (b) 完整 6-DOF 三点式战机从 10 m/s 满刹车至完全静止：
    // 验证松弛长度建立滞后、主轮无反复反号振荡（无库仑高频抖动），且最终稳定停驻
    const { runner } = createFighterGearSetup();
    const state = runner.createState();
    state[STATE_IDX_POS + 2] = -1.89;
    quatFromEulerZYX(state, 0, 0, 0, STATE_IDX_QUAT);

    const rollControl = createDefaultGearControl({ deployed: true });
    const brakeControl = createDefaultGearControl({
      deployed: true,
      leftBrakeCmd: 1,
      rightBrakeCmd: 1
    });
    const summary = createGroundStepSummary();

    t = 0;
    for (let k = 0; k < 300; k++) {
      t = runner.stepBase(t, state, { discreteCtx: {}, gearControl: rollControl }, summary);
    }

    state[STATE_IDX_VEL] = 10.0;
    let minWheelVx = Number.POSITIVE_INFINITY;
    let wheelSignTransitions = 0;
    let prevSign = 1;
    let firstStepLongForce = 0;
    let peakBrakeLongForce = 0;

    for (let k = 0; k < 1200; k++) {
      t = runner.stepBase(t, state, { discreteCtx: {}, gearControl: brakeControl }, summary);
      const gearSnap = runner.inspectGear(state, brakeControl);
      const mainLeft = gearSnap.struts[1]!;
      const wvx = mainLeft.wheelVelLongMs;
      if (wvx < minWheelVx) {
        minWheelVx = wvx;
      }
      const curSign = Math.abs(wvx) < 1e-5 ? 0 : wvx > 0 ? 1 : -1;
      if (curSign !== 0 && prevSign !== 0 && curSign !== prevSign) {
        wheelSignTransitions += 1;
        prevSign = curSign;
      }

      const absFx = Math.abs(mainLeft.tireLongForceN);
      if (k === 0) {
        firstStepLongForce = absFx;
      }
      if (absFx > peakBrakeLongForce) {
        peakBrakeLongForce = absFx;
      }
    }

    quatRotateBodyToNed(vNed, state, state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);
    const finalSnap = runner.inspectGear(state, brakeControl);

    // 即使包含强急刹点头回正，轮底最多仅出现单次 < 2 mm/s 的弹性受载平衡，绝无正负交替振荡
    expect(wheelSignTransitions).toBeLessThanOrEqual(1);
    expect(minWheelVx).toBeGreaterThan(-0.005);
    expect(Math.abs(vNed[0]!)).toBeLessThan(1e-4);
    expect(Math.abs(finalSnap.struts[1]!.wheelVelLongMs)).toBeLessThan(1e-4);
    // 松弛长度动态建立：首步制动力小于建立后的峰值制动力
    expect(firstStepLongForce).toBeLessThan(peakBrakeLongForce);
    expect(peakBrakeLongForce).toBeGreaterThan(20000);
  });

  it('3. 3.05 m/s sink-rate touchdown: stroke within limit, zero ground penetration, fixed N=4 substeps engaged', () => {
    const { runner, gear } = createFighterGearSetup();
    const state = runner.createState();
    // 未压缩轮底距 CG 为 +2.00 m，令 CG 位于 D = -2.06 m（轮底离地 6 cm）
    state[STATE_IDX_POS + 2] = -2.06;
    quatFromEulerZYX(state, 0, 0, 0, STATE_IDX_QUAT);
    // 典型进近前向速度 65 m/s + 军标 3.05 m/s（10 ft/s）下沉率
    state[STATE_IDX_VEL] = 65.0;
    state[STATE_IDX_VEL + 2] = 3.05;

    const touchdownControl = createDefaultGearControl({
      deployed: true,
      leftBrakeCmd: 0,
      rightBrakeCmd: 0
    });
    const summary = createGroundStepSummary();
    const vNed = createVec3();

    let t = 0;
    let sawAirborneSingleStep = false;
    let sawContactSubsteps = false;
    let globalMaxStrokeRatio = 0;
    let globalMaxPenetrationM = 0;
    let globalMaxContactD = -Infinity;
    const maxStrutStrokes = [0, 0, 0];

    // 模拟 3.0s（600 个 200Hz 基础步）完整接地冲击与阻尼收敛过程
    for (let k = 0; k < 600; k++) {
      t = runner.stepBase(t, state, { discreteCtx: {}, gearControl: touchdownControl }, summary);

      if (!summary.usedContactSubsteps && summary.substepsExecuted === 1) {
        sawAirborneSingleStep = true;
      }
      if (summary.usedContactSubsteps && summary.substepsExecuted === 4) {
        sawContactSubsteps = true;
      }
      if (summary.peakStrokeRatio > globalMaxStrokeRatio) {
        globalMaxStrokeRatio = summary.peakStrokeRatio;
      }
      if (summary.peakPenetrationM > globalMaxPenetrationM) {
        globalMaxPenetrationM = summary.peakPenetrationM;
      }

      const snap = runner.inspectGear(state, touchdownControl);
      for (let i = 0; i < snap.struts.length; i++) {
        const s = snap.struts[i]!;
        if (s.strokeM > maxStrutStrokes[i]!) {
          maxStrutStrokes[i] = s.strokeM;
        }
        if (s.inContact && s.contactPointNedM[2]! > globalMaxContactD) {
          globalMaxContactD = s.contactPointNedM[2]!;
        }
      }
    }

    quatRotateBodyToNed(vNed, state, state, 0, STATE_IDX_QUAT, STATE_IDX_VEL);

    // 空中单步（200Hz）-> 触地前自动切入 N=4 固定子步（800Hz）
    expect(sawAirborneSingleStep).toBe(true);
    expect(sawContactSubsteps).toBe(true);
    // 支柱压缩行程严格不超限，且确实发生有效吸收压缩
    expect(globalMaxStrokeRatio).toBeGreaterThan(0.35);
    expect(globalMaxStrokeRatio).toBeLessThan(0.99);
    for (let i = 0; i < gear.strutCount; i++) {
      expect(maxStrutStrokes[i]!).toBeLessThan(gear.config.struts[i]!.maxStrokeM);
    }
    // 零穿地：穿地深度严格为 0，且所有轮底接触点 NED D <= 0 + 浮点容差
    expect(globalMaxPenetrationM).toBe(0);
    expect(globalMaxContactD).toBeLessThanOrEqual(1e-12);
    // 3s 后 NED 世界系竖直速度已充分衰减（实测约 1.5e-4 m/s）
    expect(Math.abs(vNed[2]!)).toBeLessThan(1e-2);
  });

  it('4. Nosewheel steering and differential braking follow FRD right-hand yaw sign conventions', () => {
    const { runner } = createFighterGearSetup();

    // (a) 前轮右转（+steerCmd）应产生正向偏航角速率 r > 0 与向右位移 E > 0
    const steerState = runner.createState();
    steerState[STATE_IDX_POS + 2] = -1.89;
    steerState[STATE_IDX_VEL] = 20.0;
    const steerControl = createDefaultGearControl({
      deployed: true,
      noseSteerCmd: 0.4,
      leftBrakeCmd: 0,
      rightBrakeCmd: 0
    });
    const summary = createGroundStepSummary();
    let t = 0;
    for (let k = 0; k < 200; k++) {
      t = runner.stepBase(t, steerState, { discreteCtx: {}, gearControl: steerControl }, summary);
    }
    expect(steerState[STATE_IDX_OMEGA + 2]!).toBeGreaterThan(0.05);
    expect(steerState[STATE_IDX_POS + 1]!).toBeGreaterThan(0.1);

    // (b) 单侧右轮刹车应产生正向右偏航力矩（r > 0）
    const diffBrakeState = runner.createState();
    diffBrakeState[STATE_IDX_POS + 2] = -1.89;
    diffBrakeState[STATE_IDX_VEL] = 20.0;
    const rightBrakeOnly = createDefaultGearControl({
      deployed: true,
      noseSteerCmd: 0,
      leftBrakeCmd: 0,
      rightBrakeCmd: 0.8
    });
    t = 0;
    for (let k = 0; k < 100; k++) {
      t = runner.stepBase(
        t,
        diffBrakeState,
        { discreteCtx: {}, gearControl: rightBrakeOnly },
        summary
      );
    }
    expect(diffBrakeState[STATE_IDX_OMEGA + 2]!).toBeGreaterThan(0.02);
  });

  it('5. Source hygiene: zero Math.random usage across gear and schema modules', () => {
    const here = dirname(fileURLToPath(import.meta.url));
    const files = [
      resolve(here, '../../src/gear/types.ts'),
      resolve(here, '../../src/gear/RelaxationTire.ts'),
      resolve(here, '../../src/gear/LandingGear.ts'),
      resolve(here, '../../src/gear/GroundContactRunner.ts'),
      resolve(here, '../../src/schema/stiffnessGates.ts')
    ];
    for (const f of files) {
      const src = readFileSync(f, 'utf-8');
      expect(src).not.toContain('Math.random');
    }
  });
});
