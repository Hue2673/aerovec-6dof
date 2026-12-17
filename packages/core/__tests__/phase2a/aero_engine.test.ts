import { describe, expect, it } from 'vitest';
import {
  AeroEngine,
  CoupledTableModel,
  createAeroEvalInput,
  createAeroTelemetryLedger,
  PostStallFallback,
  type AeroEvalInput,
  type AeroSubModel,
  type BodyAeroCoeffs
} from '../../src/index.js';

const DEG = Math.PI / 180;

describe('Phase 2a - AeroEngine Interior Convex Blending, Moment Shift & Ground Effect', () => {
  it('verifies interior transition convex blend: zero extrapolation outside, zero fallback call in core, smooth blend in interior band', () => {
    let tableCalls = 0;
    let fallbackCalls = 0;

    const mockTable: AeroSubModel = {
      fidelity: 'wind_tunnel',
      evaluateBodyCoeffs(_input: AeroEvalInput, out: BodyAeroCoeffs) {
        tableCalls++;
        out.cx = -0.05;
        out.cy = 0.02;
        out.cz = -0.80;
        out.cl = 0.01;
        out.cm = -0.04;
        out.cn = 0.03;
      }
    };

    const mockFallback: AeroSubModel = {
      fidelity: 'parametric_open',
      evaluateBodyCoeffs(_input: AeroEvalInput, out: BodyAeroCoeffs) {
        fallbackCalls++;
        out.cx = -0.25;
        out.cy = -0.10;
        out.cz = -1.60;
        out.cl = -0.05;
        out.cm = -0.20;
        out.cn = 0.11;
      }
    };

    const engine = new AeroEngine({
      geometry: { wingAreaM2: 28, wingSpanM: 10, meanChordM: 3.5 },
      momentRefM: [0, 0, 0],
      primaryModel: mockTable,
      fallbackModel: mockFallback,
      validity: {
        alphaMinRad: -10 * DEG,
        alphaMaxRad: 40 * DEG,
        betaMinRad: -30 * DEG,
        betaMaxRad: 30 * DEG,
        machMin: 0.0,
        machMax: 0.8
      },
      transitionWidth: {
        dAlphaRad: 5 * DEG,
        dBetaRad: 5 * DEG,
        dMach: 0.1
      }
    });

    const input = createAeroEvalInput();
    const ledger = createAeroTelemetryLedger();
    input.airspeedMS = 150;
    input.densityKgM3 = 1.225;
    input.altitudeAglM = 2000;

    // 1. 表核心区（alpha=10°, beta=0°, M=0.4）：w === 1，禁止调用 fallbackModel（零重算）
    input.alphaRad = 10 * DEG;
    input.betaRad = 0;
    input.mach = 0.4;
    tableCalls = 0;
    fallbackCalls = 0;
    engine.evaluate(input, ledger);
    expect(ledger.tableWeight).toBe(1);
    expect(ledger.tableEvaluated).toBe(true);
    expect(ledger.fallbackEvaluated).toBe(false);
    expect(tableCalls).toBe(1);
    expect(fallbackCalls).toBe(0);
    expect(ledger.totalCoeffs.cz).toBeCloseTo(-0.80, 12);
    expect(ledger.activeFidelity).toBe('wind_tunnel');

    // 2. 内侧过渡带中点（alpha=37.5° 处于 [35°, 40°] 中点，beta=0°, M=0.4）：w === 0.5
    input.alphaRad = 37.5 * DEG;
    tableCalls = 0;
    fallbackCalls = 0;
    engine.evaluate(input, ledger);
    expect(ledger.tableWeight).toBeCloseTo(0.5, 12);
    expect(ledger.tableEvaluated).toBe(true);
    expect(ledger.fallbackEvaluated).toBe(true);
    expect(tableCalls).toBe(1);
    expect(fallbackCalls).toBe(1);
    expect(ledger.totalCoeffs.cz).toBeCloseTo(0.5 * -0.80 + 0.5 * -1.60, 12);
    expect(ledger.totalCoeffs.cm).toBeCloseTo(0.5 * -0.04 + 0.5 * -0.20, 12);
    expect(ledger.activeFidelity).toBe('synthetic_extension');

    // 3. 表外区域（alpha=45° > 40° 或 M=0.85 > 0.8）：w === 0，禁止调用 primaryModel（杜绝表外外推）
    input.alphaRad = 45 * DEG;
    tableCalls = 0;
    fallbackCalls = 0;
    engine.evaluate(input, ledger);
    expect(ledger.tableWeight).toBe(0);
    expect(ledger.tableEvaluated).toBe(false);
    expect(ledger.fallbackEvaluated).toBe(true);
    expect(tableCalls).toBe(0);
    expect(fallbackCalls).toBe(1);
    expect(ledger.totalCoeffs.cz).toBeCloseTo(-1.60, 12);
    expect(ledger.activeFidelity).toBe('parametric_open');
  });

  it('verifies moment reference transfer M_cg = M_ref + (r_ref - r_cg) x F_aero linearly with r_cg (< 1e-12)', () => {
    const constModel: AeroSubModel = {
      fidelity: 'parametric_open',
      evaluateBodyCoeffs(_input, out) {
        out.cx = -0.1;
        out.cy = 0.05;
        out.cz = -0.6;
        out.cl = 0.02;
        out.cm = -0.03;
        out.cn = 0.01;
      }
    };

    const rRef = [1.2, 0.0, -0.1] as const;
    const engine = new AeroEngine({
      geometry: { wingAreaM2: 30, wingSpanM: 10, meanChordM: 3.0 },
      momentRefM: rRef,
      primaryModel: constModel
    });

    const input = createAeroEvalInput();
    const ledger = createAeroTelemetryLedger();
    input.airspeedMS = 100;
    input.densityKgM3 = 1.225;

    const cgCandidates = [
      [1.2, 0.0, -0.1],
      [0.7, 0.2, 0.15],
      [1.8, -0.3, -0.4]
    ] as const;

    for (const cg of cgCandidates) {
      input.cgM[0] = cg[0];
      input.cgM[1] = cg[1];
      input.cgM[2] = cg[2];
      engine.evaluate(input, ledger);

      const dx = rRef[0] - cg[0];
      const dy = rRef[1] - cg[1];
      const dz = rRef[2] - cg[2];
      const Fx = ledger.forceBodyN[0]!;
      const Fy = ledger.forceBodyN[1]!;
      const Fz = ledger.forceBodyN[2]!;

      const expMx = ledger.momentRefNm[0]! + (dy * Fz - dz * Fy);
      const expMy = ledger.momentRefNm[1]! + (dz * Fx - dx * Fz);
      const expMz = ledger.momentRefNm[2]! + (dx * Fy - dy * Fx);

      expect(Math.abs(ledger.momentCgNm[0]! - expMx) / Math.max(1, Math.abs(expMx))).toBeLessThan(1e-12);
      expect(Math.abs(ledger.momentCgNm[1]! - expMy) / Math.max(1, Math.abs(expMy))).toBeLessThan(1e-12);
      expect(Math.abs(ledger.momentCgNm[2]! - expMz) / Math.max(1, Math.abs(expMz))).toBeLessThan(1e-12);
    }
  });

  it('verifies McCormick ground effect only alters ΔCD (projected to X/Z) and ΔCm, respects etaMin and stall washout', () => {
    const geom = { wingAreaM2: 27.87, wingSpanM: 9.144, meanChordM: 3.45 };
    const stableModel = new CoupledTableModel({
      fidelity: 'parametric_open',
      axes: 'stability',
      geometry: geom,
      c1Tables: [{ axes: [{ variable: 'alpha', grid: new Float64Array([0]) }], values: new Float64Array([0.08]) }], // CD = 0.08
      c2Tables: [{ axes: [{ variable: 'alpha', grid: new Float64Array([0]) }], values: new Float64Array([0.03]) }], // CY = 0.03
      c3Tables: [{ axes: [{ variable: 'alpha', grid: new Float64Array([0]) }], values: new Float64Array([0.90]) }], // CL = 0.90
      clTables: [{ axes: [{ variable: 'alpha', grid: new Float64Array([0]) }], values: new Float64Array([0.01]) }],
      cmTables: [{ axes: [{ variable: 'alpha', grid: new Float64Array([0]) }], values: new Float64Array([-0.02]) }],
      cnTables: [{ axes: [{ variable: 'alpha', grid: new Float64Array([0]) }], values: new Float64Array([0.005]) }]
    });

    const geCfg = {
      enabled: true,
      oswaldE: 0.8,
      aspectRatio: 3.0,
      kDownwash: 0.08,
      etaMin: 0.15,
      alphaAttachFullRad: 14 * DEG,
      alphaAttachZeroRad: 24 * DEG
    };

    const engine = new AeroEngine({
      geometry: geom,
      momentRefM: [0, 0, 0],
      primaryModel: stableModel,
      groundEffect: geCfg,
      stores: [
        {
          id: 'pylon_tank',
          cdSubsonic: 0.015,
          cdTransonicPeak: 0.025,
          cdSupersonic: 0.018,
          attached: true
        }
      ]
    });

    const input = createAeroEvalInput();
    input.airspeedMS = 80;
    input.alphaRad = 8 * DEG;
    input.mach = 0.25;
    input.densityKgM3 = 1.225;

    // 1. 高空 OGE（h/b >= 1）：地面效应严格为 0，仅存在外挂阻力
    const ogeLedger = createAeroTelemetryLedger();
    input.altitudeAglM = 20.0;
    engine.evaluate(input, ogeLedger);
    expect(ogeLedger.groundEffectDeltaCd).toBe(0);
    expect(ogeLedger.groundEffectDeltaCm).toBe(0);
    expect(ogeLedger.storeDragDeltaCd).toBeCloseTo(0.015, 12);

    // 剥离外挂后阻力立即清零
    expect(engine.setStoreAttached('pylon_tank', false)).toBe(true);
    engine.evaluate(input, ogeLedger);
    expect(ogeLedger.storeDragDeltaCd).toBe(0);

    // 2. 低空 IGE（h/b = 0.2 < 1，未失速 w_attach = 1）：
    const igeLedger = createAeroTelemetryLedger();
    input.altitudeAglM = 0.2 * geom.wingSpanM;
    engine.evaluate(input, igeLedger);

    const kIge = (16 * 0.2) ** 2 / (1 + (16 * 0.2) ** 2);
    const expDeltaCd = -(1 - kIge) * (0.9 * 0.9) / (Math.PI * 0.8 * 3.0);
    const expDeltaCm = -0.08 * (1 - kIge) * 0.9;

    expect(igeLedger.groundEffectDeltaCd).toBeCloseTo(expDeltaCd, 12);
    expect(igeLedger.groundEffectDeltaCm).toBeCloseTo(expDeltaCm, 12);

    // 严格核验仅作用于 ΔCD（体轴 X/Z 投影）与 ΔCm，侧力/滚转/偏航完全不变
    expect(igeLedger.totalCoeffs.cy).toBeCloseTo(ogeLedger.totalCoeffs.cy, 12);
    expect(igeLedger.totalCoeffs.cl).toBeCloseTo(ogeLedger.totalCoeffs.cl, 12);
    expect(igeLedger.totalCoeffs.cn).toBeCloseTo(ogeLedger.totalCoeffs.cn, 12);
    expect(igeLedger.totalCoeffs.cm - ogeLedger.totalCoeffs.cm).toBeCloseTo(expDeltaCm, 12);
    expect(igeLedger.totalCoeffs.cx - ogeLedger.totalCoeffs.cx).toBeCloseTo(-expDeltaCd * Math.cos(8 * DEG), 12);
    expect(igeLedger.totalCoeffs.cz - ogeLedger.totalCoeffs.cz).toBeCloseTo(-expDeltaCd * Math.sin(8 * DEG), 12);

    // 3. 离地高度低于 etaMin 时按 etaMin 钳位，不发散
    const clampedLedger = createAeroTelemetryLedger();
    input.altitudeAglM = 0.01;
    engine.evaluate(input, clampedLedger);
    const kMin = (16 * geCfg.etaMin) ** 2 / (1 + (16 * geCfg.etaMin) ** 2);
    expect(clampedLedger.groundEffectDeltaCd).toBeCloseTo(
      -(1 - kMin) * (0.9 * 0.9) / (Math.PI * 0.8 * 3.0),
      12
    );

    // 4. 失速区（alpha = 30° >= 24°）：附着流权重退化为 0，地面效应自动清零
    input.alphaRad = 30 * DEG;
    engine.evaluate(input, clampedLedger);
    expect(clampedLedger.groundEffectDeltaCd).toBe(0);
    expect(clampedLedger.groundEffectDeltaCm).toBe(0);
  });

  it('protects rotary damping with max(V, V_min) while keeping true V for dynamic pressure', () => {
    const geom = { wingAreaM2: 20, wingSpanM: 10, meanChordM: 2.5 };
    const fallback = new PostStallFallback({
      geometry: geom,
      cd90: 1.8,
      cnMax: 1.7,
      cx0: 0.03,
      vMinMS: 8.0
    });
    const engine = new AeroEngine({
      geometry: geom,
      momentRefM: [0, 0, 0],
      primaryModel: fallback
    });

    const input = createAeroEvalInput();
    const ledger = createAeroTelemetryLedger();
    input.airspeedMS = 0.0;
    input.pRadS = 5.0;
    input.qRadS = -3.0;
    input.rRadS = 2.0;
    input.densityKgM3 = 1.225;

    engine.evaluate(input, ledger);
    expect(ledger.dynamicPressurePa).toBe(0);
    expect(Number.isFinite(ledger.totalCoeffs.cl)).toBe(true);
    expect(Number.isFinite(ledger.totalCoeffs.cm)).toBe(true);
    expect(Number.isFinite(ledger.totalCoeffs.cn)).toBe(true);
    expect(ledger.forceBodyN[0]).toBe(0);
    expect(ledger.momentCgNm[1]).toBe(0);
  });
});
