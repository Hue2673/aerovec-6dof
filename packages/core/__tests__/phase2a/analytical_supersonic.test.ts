import { describe, expect, it } from 'vitest';
import {
  AeroEngine,
  compute3DWingLiftSlope,
  compute3DWingZeroLiftDrag,
  computeAerodynamicCenterShift,
  computeJorgensenBodyNormalForce,
  createAeroEvalInput,
  createAeroTelemetryLedger,
  evaluateCrossflowDragCoeff,
  SlenderBodyJorgensenModel
} from '../../src/index.js';

const DEG = Math.PI / 180;

describe('Phase 2a - 3D Analytical Supersonic Wing & Full Jorgensen/Nielsen Slender Body', () => {
  it('verifies 3D subsonic Helmbold, smooth transonic wave drag/AC shift, and 3D supersonic tip-corrected lift slope', () => {
    const rectWing = {
      aspectRatio: 4.0,
      halfChordSweepRad: 0.0,
      thicknessRatio: 0.05,
      cd0Subsonic: 0.018,
      waveDragPeak: 0.028,
      oswaldE: 0.82
    };

    // 超声速 M = 2.0，零后掠矩形翼应精确匹配 4/beta * (1 - 1/(2*A*beta))
    const machSup = 2.0;
    const beta = Math.sqrt(machSup * machSup - 1);
    const expectedSupSlope = (4 / beta) * (1 - 1 / (2 * rectWing.aspectRatio * beta));
    expect(compute3DWingLiftSlope(machSup, rectWing)).toBeCloseTo(expectedSupSlope, 12);

    // 亚声速 M = 0.4 Helmbold 公式
    const betaSub = Math.sqrt(1 - 0.4 * 0.4);
    const expectedSubSlope =
      (2 * Math.PI * rectWing.aspectRatio) /
      (2 + Math.sqrt(4 + rectWing.aspectRatio ** 2 * betaSub ** 2));
    expect(compute3DWingLiftSlope(0.4, rectWing)).toBeCloseTo(expectedSubSlope, 12);

    // 跨声速波阻峰高于亚声速且超声速缓降；气动中心平滑后移 0 -> +0.20 cbar
    const cdSub = compute3DWingZeroLiftDrag(0.7, rectWing);
    const cdTrans = compute3DWingZeroLiftDrag(1.05, rectWing);
    const cdSup = compute3DWingZeroLiftDrag(2.5, rectWing);
    expect(cdTrans).toBeGreaterThan(cdSub + 0.02);
    expect(cdSup).toBeLessThan(cdTrans);
    expect(cdSup).toBeGreaterThan(cdSub);

    expect(computeAerodynamicCenterShift(0.7)).toBe(0);
    expect(computeAerodynamicCenterShift(1.05)).toBeCloseTo(0.1, 6);
    expect(computeAerodynamicCenterShift(1.5)).toBeCloseTo(0.2, 12);
  });

  it('matches analytical Jorgensen 30-deg high-AoA induced-drag deceleration within < 1% and separates power-on/power-off CA', () => {
    const d = 0.16; // 160 mm 弹径
    const Ar = (Math.PI * d * d) / 4;
    const length = 3.2;
    const Ap = d * length;
    const eta = 0.68;
    const massKg = 100.0;

    // 构造纯弹体（不含翼面）直接核验 Jorgensen 解析诱导阻力掉速
    const machGrid = new Float64Array([0.5, 1.0, 1.5, 2.5, 4.0]);
    const caOn = new Float64Array([0.22, 0.45, 0.36, 0.26, 0.21]);
    const caOff = new Float64Array([0.38, 0.68, 0.56, 0.44, 0.36]);

    const bodyOnlyModel = new SlenderBodyJorgensenModel({
      fidelity: 'illustrative',
      geometry: { wingAreaM2: Ar, wingSpanM: d, meanChordM: d, refDiameterM: d },
      baseAreaM2: Ar,
      refAreaM2: Ar,
      planformAreaM2: Ap,
      etaCrossflow: eta,
      bodyCpFromRefM: -0.35,
      machGrid,
      caPowerOn: caOn,
      caPowerOff: caOff,
      clp: -0.2,
      cmq: -25.0,
      cnr: -25.0,
      vMinMS: 10.0
    });

    const engine = new AeroEngine({
      geometry: { wingAreaM2: Ar, wingSpanM: d, meanChordM: d, refDiameterM: d },
      momentRefM: [0, 0, 0],
      primaryModel: bodyOnlyModel
    });

    const input = createAeroEvalInput();
    const ledger = createAeroTelemetryLedger();
    const alpha = 30 * DEG;
    const mach = 2.5;
    const speedOfSound = 299.5;
    input.airspeedMS = mach * speedOfSound;
    input.alphaRad = alpha;
    input.betaRad = 0;
    input.mach = mach;
    input.densityKgM3 = 0.4135; // ~10 km 密度
    input.powerOn = false;

    engine.evaluate(input, ledger);

    // 解析 Jorgensen 理论值：
    const sinA = Math.sin(alpha);
    const cosA = Math.cos(alpha);
    const cdc = evaluateCrossflowDragCoeff(mach * sinA);
    const cnTheory = Math.sin(2 * alpha) * Math.cos(0.5 * alpha) + eta * cdc * (Ap / Ar) * sinA * sinA;
    const ca0Off = 0.44; // M = 2.5 时 caOff
    const caTheory = ca0Off * cosA;
    // 沿速度方向的阻力系数 CD = CA * cos(alpha) + CN * sin(alpha)
    const cdTheory = caTheory * cosA + cnTheory * sinA;
    const qbar = 0.5 * input.densityKgM3 * input.airspeedMS * input.airspeedMS;
    const decelTheory = (qbar * Ar * cdTheory) / massKg;

    // 由 AeroEngine FRD 体轴力投影至气流逆向计算真实掉速加速度
    const dragBodyN = -(ledger.forceBodyN[0]! * cosA + ledger.forceBodyN[2]! * sinA);
    const decelActual = dragBodyN / massKg;

    expect(Math.abs(decelActual - decelTheory) / decelTheory).toBeLessThan(0.01);
    expect(Math.abs(decelActual - decelTheory) / decelTheory).toBeLessThan(1e-12);
    expect(
      Math.abs(computeJorgensenBodyNormalForce(alpha, mach, 1, Ap / Ar, eta) - cnTheory) / cnTheory
    ).toBeLessThan(1e-12);

    // 核验 power-on 与 power-off 底阻差异（停车滑翔轴向阻力严格高于工作期）
    const cxOff = ledger.totalCoeffs.cx;
    input.powerOn = true;
    engine.evaluate(input, ledger);
    const cxOn = ledger.totalCoeffs.cx;
    expect(Math.abs(cxOff)).toBeGreaterThan(Math.abs(cxOn) * 1.4);
  });

  it('verifies Nielsen fin interference and AeroVec signConventions on finned slender vehicle', () => {
    const d = 0.16;
    const Ar = (Math.PI * d * d) / 4;
    const finnedModel = new SlenderBodyJorgensenModel({
      fidelity: 'illustrative',
      geometry: { wingAreaM2: Ar, wingSpanM: d, meanChordM: d, refDiameterM: d },
      baseAreaM2: Ar,
      refAreaM2: Ar,
      planformAreaM2: d * 3.0,
      etaCrossflow: 0.65,
      bodyCpFromRefM: 0.3,
      finSet: {
        exposedAreaM2: 0.08,
        aspectRatio: 1.8,
        halfChordSweepRad: 35 * DEG,
        cpFromRefM: -1.1,
        kWingOnBody: 1.25,
        kBodyOnWing: 0.35,
        kControlTotal: 1.15,
        finControlAreaRatio: 1.0,
        rollMomentArmM: 0.22
      },
      machGrid: new Float64Array([0.5, 2.0, 4.0]),
      caPowerOn: new Float64Array([0.25, 0.30, 0.22]),
      caPowerOff: new Float64Array([0.40, 0.48, 0.38]),
      clp: -0.5,
      cmq: -30,
      cnr: -30,
      vMinMS: 10
    });

    const input = createAeroEvalInput();
    input.airspeedMS = 600;
    input.mach = 2.0;
    input.densityKgM3 = 0.6;
    const coeffs = { cx: 0, cy: 0, cz: 0, cl: 0, cm: 0, cn: 0 };

    // 正升降舵（后缘下偏）-> 负 Cm（低头）
    input.deltaERad = 10 * DEG;
    input.deltaARad = 0;
    input.deltaRRad = 0;
    finnedModel.evaluateBodyCoeffs(input, coeffs);
    expect(coeffs.cm).toBeLessThan(0);

    // 正副翼（右副翼上偏）-> 正 Cl（右滚）
    input.deltaERad = 0;
    input.deltaARad = 10 * DEG;
    input.deltaRRad = 0;
    finnedModel.evaluateBodyCoeffs(input, coeffs);
    expect(coeffs.cl).toBeGreaterThan(0);

    // 正方向舵（后缘左偏）-> 负 Cn（机头左偏）
    input.deltaERad = 0;
    input.deltaARad = 0;
    input.deltaRRad = 10 * DEG;
    finnedModel.evaluateBodyCoeffs(input, coeffs);
    expect(coeffs.cn).toBeLessThan(0);
  });
});
