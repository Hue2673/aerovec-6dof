import { describe, expect, it } from 'vitest';
import {
  createMassSnapshot,
  MassPropertiesModel,
  SixDofBody,
  STATE_IDX_VAR_MASS
} from '../../src/index.js';

describe('Phase 1 - Dynamic Mass, Parallel Axis Theorem (Full I_xz) & Mass Conservation', () => {
  it('matches hand-calculated CG and full 3x3 inertia tensor (including I_xz) before and after store jettison (< 1e-12)', () => {
    const model = new MassPropertiesModel({
      airframe: {
        id: 'airframe',
        massKg: 8000,
        positionM: [0.0, 0.0, 0.0],
        inertia: { ixx: 12000, iyy: 70000, izz: 80000, ixz: 1250 }
      },
      variableMasses: [
        {
          id: 'fwd_tank',
          maxMassKg: 2000,
          initialMassKg: 1000,
          fullPositionM: [1.5, 0.0, -0.4],
          emptyPositionM: [1.1, 0.0, -0.2],
          fullInertia: { ixx: 300, iyy: 600, izz: 700, ixz: 40 }
        }
      ],
      stores: [
        {
          id: 'wing_store_r',
          massKg: 250,
          positionM: [-0.8, 3.2, 0.5],
          inertia: { ixx: 12, iyy: 85, izz: 90, ixy: 3, ixz: -5, iyz: 2 },
          attached: true
        }
      ]
    });

    const state = new Float64Array(1);
    model.writeInitialVariableMasses(state, 0);
    const snap = createMassSnapshot();
    model.evaluateInPlace(state, 0, snap);

    // 手算解析值（半箱油 frac = 0.5 -> fwd_tank 位置 = [1.3, 0, -0.3]，自身惯量 * 0.5）
    const components = [
      { m: 8000, r: [0, 0, 0], ixx: 12000, iyy: 70000, izz: 80000, ixy: 0, ixz: 1250, iyz: 0 },
      { m: 1000, r: [1.3, 0, -0.3], ixx: 150, iyy: 300, izz: 350, ixy: 0, ixz: 20, iyz: 0 },
      { m: 250, r: [-0.8, 3.2, 0.5], ixx: 12, iyy: 85, izz: 90, ixy: 3, ixz: -5, iyz: 2 }
    ];

    const verifyAgainstHand = (active: typeof components) => {
      let M = 0;
      let mx = 0, my = 0, mz = 0;
      for (const c of active) {
        M += c.m;
        mx += c.m * c.r[0]!;
        my += c.m * c.r[1]!;
        mz += c.m * c.r[2]!;
      }
      const cg = [mx / M, my / M, mz / M];
      let Ixx = 0, Iyy = 0, Izz = 0, Ixy = 0, Ixz = 0, Iyz = 0;
      for (const c of active) {
        const dx = c.r[0]! - cg[0]!;
        const dy = c.r[1]! - cg[1]!;
        const dz = c.r[2]! - cg[2]!;
        Ixx += c.ixx + c.m * (dy * dy + dz * dz);
        Iyy += c.iyy + c.m * (dx * dx + dz * dz);
        Izz += c.izz + c.m * (dx * dx + dy * dy);
        Ixy += c.ixy + c.m * dx * dy;
        Ixz += c.ixz + c.m * dx * dz;
        Iyz += c.iyz + c.m * dy * dz;
      }

      expect(Math.abs(snap.totalMassKg - M) / M).toBeLessThan(1e-12);
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(snap.cgM[i]! - cg[i]!)).toBeLessThan(1e-12);
      }

      const expectedMat = [
        Ixx, -Ixy, -Ixz,
        -Ixy, Iyy, -Iyz,
        -Ixz, -Iyz, Izz
      ];
      for (let i = 0; i < 9; i++) {
        const scale = Math.max(1, Math.abs(expectedMat[i]!));
        expect(Math.abs(snap.inertia[i]! - expectedMat[i]!) / scale).toBeLessThan(1e-12);
      }
    };

    verifyAgainstHand(components);

    // 挂载剥离后立即重算验证
    expect(model.setStoreAttached('wing_store_r', false)).toBe(true);
    model.evaluateInPlace(state, 0, snap);
    verifyAgainstHand(components.slice(0, 2));
  });

  it('prevents negative tank mass inside every RK4 stage via smooth empty-tank cutoff and preserves mass conservation', () => {
    const model = new MassPropertiesModel({
      airframe: {
        id: 'rocket_body',
        massKg: 50,
        positionM: [0, 0, 0],
        inertia: { ixx: 1.5, iyy: 25, izz: 25 }
      },
      variableMasses: [
        {
          id: 'propellant',
          maxMassKg: 10,
          initialMassKg: 10,
          fullPositionM: [-0.5, 0, 0],
          fullInertia: { ixx: 0.2, iyy: 2.0, izz: 2.0 },
          emptyCutoffKg: 0.05
        }
      ]
    });

    const body = new SixDofBody(model);
    const state = body.createState();
    const dt = 0.01;
    let t = 0;
    let minStageMassSeen = Infinity;

    for (let step = 0; step < 300; step++) {
      t = body.step(t, dt, state, {
        gravityMode: 'zero',
        discreteCtx: undefined,
        evaluator: (_time, st, _mass, _ctx, outLoads) => {
          const mProp = st[STATE_IDX_VAR_MASS]!;
          if (mProp < minStageMassSeen) {
            minStageMassSeen = mProp;
          }
          // 故意在整个 3 秒内持续下发 10 kg/s 高燃烧率（远超 10 kg 总装药）
          outLoads.commandedBurnRatesKgS[0] = 10.0;
        }
      });
    }

    // 任何 RK4 子阶段内均未出现负质量
    expect(minStageMassSeen).toBeGreaterThanOrEqual(0);
    // 质量耗尽后收敛到接近 0（处于平滑截止余量内）且不再变为 NaN/负数
    expect(state[STATE_IDX_VAR_MASS]!).toBeGreaterThanOrEqual(0);
    expect(state[STATE_IDX_VAR_MASS]!).toBeLessThan(1e-2);
    const finalMass = body.evaluateMass(state);
    expect(finalMass.totalMassKg).toBeCloseTo(50 + state[STATE_IDX_VAR_MASS]!, 12);
  });
});
