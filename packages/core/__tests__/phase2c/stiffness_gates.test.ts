import { describe, expect, it } from 'vitest';
import {
  checkActuatorStiffnessGate,
  checkTireRelaxationStiffnessGate,
  createActuatorSpecSchema,
  LandingGearSystem,
  landingGearSystemConfigSchema,
  type LandingGearSystemConfigInput
} from '../../src/index.js';

function makeValidGearConfig(
  overrides?: Partial<LandingGearSystemConfigInput>
): LandingGearSystemConfigInput {
  return {
    baseStepDtSec: 0.005, // 200Hz
    substepsOnContact: 4, // 800Hz => dt_sub = 0.00125s
    groundNedZM: 0,
    maxGroundSpeedMs: 110,
    struts: [
      {
        id: 'nose',
        attachPointM: [3.2, 0, 0.45],
        uncompressedLengthM: 1.55,
        maxStrokeM: 0.45,
        springStiffnessNPerM: 1.0e5,
        compressionDampingNsPerM: 2.2e4,
        reboundDampingNsPerM: 5.0e4,
        steerable: true,
        maxSteerAngleRad: 0.55,
        brakeGroup: 'none',
        tire: {
          relaxationLengthLongM: 0.45,
          relaxationLengthLatM: 0.45,
          rollingFrictionCoeff: 0.02,
          brakeFrictionCoeff: 0.65,
          lateralFrictionCoeff: 0.85,
          bristleStiffnessNPerM: 2.0e5,
          bristleDampingNsPerM: 3.0e4
        }
      }
    ],
    ...overrides
  };
}

describe('Phase 2c: Zod stiffness gates (actuator tau >= 4*dt & tire V_max*dt_sub/L < 2)', () => {
  it('enforces continuous actuator tau >= 4*dt and flags discrete fallback otherwise', () => {
    const dt = 0.005; // 200Hz => min tau = 0.020s

    const passGate = checkActuatorStiffnessGate(0.02, dt);
    expect(passGate.ok).toBe(true);
    expect(passGate.mode).toBe('continuous_rk4');
    expect(passGate.ratio).toBeCloseTo(4, 12);

    const failGate = checkActuatorStiffnessGate(0.0199, dt);
    expect(failGate.ok).toBe(false);
    expect(failGate.mode).toBe('discrete_exact');

    const strictSchema = createActuatorSpecSchema(dt, false);
    expect(
      strictSchema.safeParse({ minPos: -0.4, maxPos: 0.4, maxRate: 1.0, tauSec: 0.02 }).success
    ).toBe(true);
    expect(
      strictSchema.safeParse({ minPos: -0.4, maxPos: 0.4, maxRate: 1.0, tauSec: 0.015 }).success
    ).toBe(false);

    // 允许解析指数离散回退的 Schema 接收快作动器
    const fallbackSchema = createActuatorSpecSchema(dt, true);
    expect(
      fallbackSchema.safeParse({ minPos: -0.4, maxPos: 0.4, maxRate: 1.0, tauSec: 0.005 }).success
    ).toBe(true);
  });

  it('enforces tire relaxation length stiffness gate V_max * dt_sub / L < 2', () => {
    // dt_sub = 0.00125s, V_max = 100 m/s:
    // L = 0.0626m => 100 * 0.00125 / 0.0626 = 1.9968 < 2 (PASS)
    const ok = checkTireRelaxationStiffnessGate(100, 0.00125, 0.0626, 0.5);
    expect(ok.ok).toBe(true);
    expect(ok.maxCourant).toBeLessThan(2);

    // L = 0.0625m => 100 * 0.00125 / 0.0625 = 2.0 >= 2 (REJECT)
    const exactBoundary = checkTireRelaxationStiffnessGate(100, 0.00125, 0.0625, 0.5);
    expect(exactBoundary.ok).toBe(false);
    expect(exactBoundary.maxCourant).toBeCloseTo(2.0, 12);

    // 侧向超限同样拒绝
    const latFail = checkTireRelaxationStiffnessGate(120, 0.00125, 0.5, 0.05);
    expect(latFail.ok).toBe(false);
    expect(latFail.lateralCourant).toBeCloseTo(3.0, 12);
  });

  it('rejects landing gear configurations violating V_max*dt_sub/L < 2 at Schema and constructor level', () => {
    const validCfg = makeValidGearConfig();
    expect(landingGearSystemConfigSchema.safeParse(validCfg).success).toBe(true);
    expect(() => new LandingGearSystem(validCfg)).not.toThrow();

    // 构造违反门禁的配置：dt_sub = 0.005/2 = 0.0025s, V_max = 120 m/s, L = 0.15m => 2.0 >= 2
    const invalidCfg = makeValidGearConfig({
      substepsOnContact: 2,
      maxGroundSpeedMs: 120,
      struts: [
        {
          id: 'main_left',
          attachPointM: [-0.5, -1.2, 0.45],
          uncompressedLengthM: 1.55,
          maxStrokeM: 0.4,
          springStiffnessNPerM: 2.5e5,
          compressionDampingNsPerM: 5.5e4,
          reboundDampingNsPerM: 1.2e5,
          brakeGroup: 'left',
          tire: {
            relaxationLengthLongM: 0.15,
            relaxationLengthLatM: 0.5,
            rollingFrictionCoeff: 0.02,
            brakeFrictionCoeff: 0.7,
            lateralFrictionCoeff: 0.85,
            bristleStiffnessNPerM: 3.0e5,
            bristleDampingNsPerM: 4.0e4
          }
        }
      ]
    });

    const parsed = landingGearSystemConfigSchema.safeParse(invalidCfg);
    expect(parsed.success).toBe(false);
    if (!parsed.success) {
      expect(parsed.error.issues[0]?.message).toContain('V_max*dt_sub/L');
    }
    expect(() => new LandingGearSystem(invalidCfg)).toThrow();
  });
});
