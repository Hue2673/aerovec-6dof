import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  accumulatePropulsionToSixDofLoads,
  analyzeControlEffectiveness,
  buildAirframeAeroEngine,
  buildAirframeTurbofanUnits,
  buildMassModelFromAirframe,
  buildVehiclePhysicsComponents,
  computeJorgensenBodyNormalForce,
  createAeroEvalInput,
  createAeroTelemetryLedger,
  createAtmosphereSample,
  createJetVanesEvaluation,
  createPropulsionOutput,
  createSolidRocketEvalResult,
  createTurbofanDiscreteState,
  createTurbofanEvalResult,
  createTvcNozzleEvaluation,
  createVec3,
  evaluateISA1976,
  extractSubsystem,
  linearizeSystem,
  quatFromEulerZYX,
  SixDofBody,
  solveTrimLM,
  STATE_IDX_OMEGA,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VEL,
  vec3Add,
  type BuiltTurbofanUnit,
  type MassPropertiesModel
} from '../../src/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

function loadJson(relPath: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as unknown;
}

interface FighterRuntime {
  readonly massModel: MassPropertiesModel;
  readonly body: SixDofBody<undefined>;
  readonly aero: ReturnType<typeof buildAirframeAeroEngine>;
  readonly units: BuiltTurbofanUnit[];
}

function buildFighterRuntime(
  airframePath: string,
  primaryAeroPath: string,
  enginePaths: Record<string, string>,
  supersonicAeroPath?: string
): FighterRuntime {
  const airRaw = loadJson(airframePath);
  const massModel = buildMassModelFromAirframe(airRaw);
  const body = new SixDofBody(massModel);
  const aero = buildAirframeAeroEngine(
    airRaw,
    loadJson(primaryAeroPath),
    supersonicAeroPath ? loadJson(supersonicAeroPath) : undefined
  );
  const engineMap: Record<string, unknown> = {};
  for (const [k, p] of Object.entries(enginePaths)) {
    engineMap[k] = loadJson(p);
  }
  const units = buildAirframeTurbofanUnits(airRaw, engineMap);
  return { massModel, body, aero, units };
}

/**
 * 在给定 (mach, altitudeM) 下用 solveTrimLM 求解稳态水平直线配平 (alpha, throttle, deltaE)，
 * 并返回 12 态中心有限差分线性化结果。
 */
function trimAndLinearizeFighter(
  rt: FighterRuntime,
  mach: number,
  altitudeM: number
) {
  const atm = evaluateISA1976(altitudeM, createAtmosphereSample());
  const vt = mach * atm.speedOfSoundMS;
  const state = rt.body.createState();
  const deriv = new Float64Array(rt.body.stateDim);
  const aeroIn = createAeroEvalInput();
  const ledger = createAeroTelemetryLedger();
  const propOut = createPropulsionOutput();
  const tfScratch = createTurbofanEvalResult();
  const zeroNozzleDefl = rt.units.map((u) => new Float64Array(u.nozzle.axisCount));

  const evalDerivs = (
    u: number,
    v: number,
    w: number,
    p: number,
    q: number,
    r: number,
    phi: number,
    theta: number,
    throttle: number,
    deltaE: number,
    deltaA: number,
    deltaR: number
  ) => {
    state[STATE_IDX_POS] = 0;
    state[STATE_IDX_POS + 1] = 0;
    state[STATE_IDX_POS + 2] = -altitudeM;
    quatFromEulerZYX(state, phi, theta, 0, STATE_IDX_QUAT);
    state[STATE_IDX_VEL] = u;
    state[STATE_IDX_VEL + 1] = v;
    state[STATE_IDX_VEL + 2] = w;
    state[STATE_IDX_OMEGA] = p;
    state[STATE_IDX_OMEGA + 1] = q;
    state[STATE_IDX_OMEGA + 2] = r;

    const discrete = createTurbofanDiscreteState(throttle);
    // 配平静态推力：若油门大于加力门槛，视为已点燃加力稳态
    const pla = rt.units[0]!.engine.mapThrottleToPla(throttle);
    const abCfg = rt.units[0]!.engine.afterburnerConfig;
    if (abCfg && pla >= abCfg.ignitePla) {
      discrete.afterburnerLit = true;
    }

    rt.body.computeDerivative(0, state, deriv, {
      gravityMode: 'inverse_square',
      discreteCtx: undefined,
      evaluator: (_t, s, mass, _ctx, outLoads) => {
        const uu = s[STATE_IDX_VEL]!;
        const vv = s[STATE_IDX_VEL + 1]!;
        const ww = s[STATE_IDX_VEL + 2]!;
        const speed = Math.hypot(uu, vv, ww);
        const alpha = Math.atan2(ww, Math.max(uu, 1e-6));
        const beta = Math.asin(Math.max(-1, Math.min(1, vv / Math.max(speed, 1e-6))));

        aeroIn.airspeedMS = speed;
        aeroIn.alphaRad = alpha;
        aeroIn.betaRad = beta;
        aeroIn.alphaDotRadS = 0;
        aeroIn.mach = speed / atm.speedOfSoundMS;
        aeroIn.densityKgM3 = atm.densityKgM3;
        aeroIn.altitudeAglM = altitudeM;
        aeroIn.pRadS = s[STATE_IDX_OMEGA]!;
        aeroIn.qRadS = s[STATE_IDX_OMEGA + 1]!;
        aeroIn.rRadS = s[STATE_IDX_OMEGA + 2]!;
        aeroIn.deltaERad = deltaE;
        aeroIn.deltaARad = deltaA;
        aeroIn.deltaRRad = deltaR;
        aeroIn.powerOn = true;
        aeroIn.cgM.set(mass.cgM);

        rt.aero.evaluate(aeroIn, ledger);
        vec3Add(outLoads.forceBodyN, outLoads.forceBodyN, ledger.forceBodyN);
        vec3Add(outLoads.momentCgNm, outLoads.momentCgNm, ledger.momentCgNm);

        const airVelBody = createVec3(uu, vv, ww);
        const spool = Math.min(1, Math.max(0, throttle / 0.77));
        for (let i = 0; i < rt.units.length; i++) {
          const unit = rt.units[i]!;
          unit.engine.evaluateWithNozzleInPlace(
            {
              spoolState: spool,
              discrete,
              mach: speed / atm.speedOfSoundMS,
              altitudeM,
              airDensityKgM3: atm.densityKgM3,
              airspeedBodyMS: airVelBody,
              cgM: mass.cgM
            },
            unit.nozzle,
            zeroNozzleDefl[i]!,
            tfScratch,
            propOut
          );
          accumulatePropulsionToSixDofLoads(propOut, outLoads);
        }
      }
    });
    return {
      uDot: deriv[STATE_IDX_VEL]!,
      vDot: deriv[STATE_IDX_VEL + 1]!,
      wDot: deriv[STATE_IDX_VEL + 2]!,
      pDot: deriv[STATE_IDX_OMEGA]!,
      qDot: deriv[STATE_IDX_OMEGA + 1]!,
      rDot: deriv[STATE_IDX_OMEGA + 2]!,
      activeFidelity: ledger.activeFidelity
    };
  };

  // z = [alphaRad, throttle, deltaERad] -> 水平直线平飞 theta = alpha
  const trim = solveTrimLM(
    (z, outR) => {
      const alpha = z[0]!;
      const throttle = z[1]!;
      const deltaE = z[2]!;
      const u = vt * Math.cos(alpha);
      const w = vt * Math.sin(alpha);
      const res = evalDerivs(u, 0, w, 0, 0, 0, 0, alpha, throttle, deltaE, 0, 0);
      outR[0] = res.uDot / 9.80665;
      outR[1] = res.wDot / 9.80665;
      outR[2] = res.qDot;
    },
    {
      initialGuess: [4 * DEG2RAD, 0.35, -2 * DEG2RAD],
      residualDim: 3,
      lowerBounds: [-8 * DEG2RAD, 0.01, -24 * DEG2RAD],
      upperBounds: [22 * DEG2RAD, 0.99, 10 * DEG2RAD],
      tolerance: 1e-9,
      maxIterations: 80
    }
  );

  const alphaTrim = trim.solution[0]!;
  const throttleTrim = trim.solution[1]!;
  const deltaETrim = trim.solution[2]!;
  const uTrim = vt * Math.cos(alphaTrim);
  const wTrim = vt * Math.sin(alphaTrim);

  // 8 态线性化：[u, w, q, theta, v, p, r, phi]，输入 [deltaE, throttle, deltaA, deltaR]
  const lin = linearizeSystem(
    (x, uIn, outXDot) => {
      const [uu, ww, qq, th, vv, pp, rr, ph] = [
        x[0]!,
        x[1]!,
        x[2]!,
        x[3]!,
        x[4]!,
        x[5]!,
        x[6]!,
        x[7]!
      ];
      const d = evalDerivs(uu, vv, ww, pp, qq, rr, ph, th, uIn[1]!, uIn[0]!, uIn[2]!, uIn[3]!);
      outXDot[0] = d.uDot;
      outXDot[1] = d.wDot;
      outXDot[2] = d.qDot;
      outXDot[3] = qq * Math.cos(ph) - rr * Math.sin(ph);
      outXDot[4] = d.vDot;
      outXDot[5] = d.pDot;
      outXDot[6] = d.rDot;
      outXDot[7] = pp + Math.tan(th) * (qq * Math.sin(ph) + rr * Math.cos(ph));
    },
    {
      xTrim: new Float64Array([uTrim, wTrim, 0, alphaTrim, 0, 0, 0, 0]),
      uTrim: new Float64Array([deltaETrim, throttleTrim, 0, 0]),
      stateNames: ['u', 'w', 'q', 'theta', 'v', 'p', 'r', 'phi'],
      inputNames: ['deltaE', 'throttle', 'deltaA', 'deltaR']
    }
  );

  const lon = extractSubsystem(lin, [0, 1, 2, 3], [0, 1]);
  const lat = extractSubsystem(lin, [4, 5, 6, 7], [2, 3]);
  const endCheck = evalDerivs(uTrim, 0, wTrim, 0, 0, 0, 0, alphaTrim, throttleTrim, deltaETrim, 0, 0);

  return {
    trim,
    alphaDeg: alphaTrim * RAD2DEG,
    throttle: throttleTrim,
    deltaEDeg: deltaETrim * RAD2DEG,
    activeFidelity: endCheck.activeFidelity,
    lonEigs: lon.eigenvalues,
    latEigs: lat.eigenvalues,
    lin
  };
}

describe('Phase 2d: End-to-end JSON Asset Trim, Linearization & Vehicle Physics Baselines', () => {
  it('1. f16_baseline trims cleanly in both subsonic wind_tunnel (M=0.45 SL) and synthetic supersonic (M=0.85 3km)', () => {
    const rt = buildFighterRuntime(
      'assets/airframes/f16_baseline.json',
      'assets/aerotables/f16_tp1538_subsonic.json',
      { f110_aven_parametric: 'assets/engines/f110_aven_parametric.json' },
      'assets/aerotables/f16_synthetic_supersonic.json'
    );

    const sub = trimAndLinearizeFighter(rt, 0.45, 0);
    expect(sub.trim.converged).toBe(true);
    expect(sub.trim.maxAbsResidual).toBeLessThan(1e-6);
    expect(sub.activeFidelity).toBe('wind_tunnel');
    expect(sub.alphaDeg).toBeGreaterThan(0);
    expect(sub.alphaDeg).toBeLessThan(10);
    expect(sub.lonEigs.length).toBe(4);
    expect(sub.latEigs.length).toBe(4);

    // 合成跨声速区 M=0.85, h=3000m（验证内侧过渡带后合成层平飞配平与模态输出）
    const trans = trimAndLinearizeFighter(rt, 0.85, 3000);
    expect(trans.trim.converged).toBe(true);
    expect(trans.trim.maxAbsResidual).toBeLessThan(1e-6);
    expect(trans.activeFidelity).toBe('synthetic_extension');
    expect(trans.alphaDeg).toBeGreaterThan(-2);
    expect(trans.alphaDeg).toBeLessThan(6);
    expect(trans.lonEigs.length).toBe(4);
    expect(trans.latEigs.length).toBe(4);
  });

  it('2. fa18_harv_tvc trims cleanly at M=0.35 / 3000m and exposes full rank-3 dual-nozzle TVCS authority', () => {
    const rt = buildFighterRuntime(
      'assets/airframes/fa18_harv_tvc.json',
      'assets/aerotables/fa18_harv_nasa.json',
      { f404_harv_vanes: 'assets/engines/f404_harv_vanes.json' }
    );

    const res = trimAndLinearizeFighter(rt, 0.35, 3000);
    expect(res.trim.converged).toBe(true);
    expect(res.trim.maxAbsResidual).toBeLessThan(1e-6);
    expect(res.activeFidelity).toBe('illustrative');
    expect(res.alphaDeg).toBeGreaterThan(2);
    expect(res.alphaDeg).toBeLessThan(18);

    // 验证双发 F404 HARV 偏流片（4 通道：左俯仰、左偏航、右俯仰、右偏航）绕质心 3 轴力矩效能满秩 = 3
    const cg = createVec3(0, 0, 0);
    const thrustEach = 60000;
    const B = new Float64Array(3 * 4);
    const eps = 1e-5;
    const evalL = createTvcNozzleEvaluation();
    const evalR = createTvcNozzleEvaluation();
    const evalMoments = (d0: number, d1: number, d2: number, d3: number) => {
      const eL = rt.units[0]!.nozzle.evaluateInPlace(
        thrustEach,
        new Float64Array([d0, d1]),
        cg,
        evalL
      );
      const eR = rt.units[1]!.nozzle.evaluateInPlace(
        thrustEach,
        new Float64Array([d2, d3]),
        cg,
        evalR
      );
      return [
        eL.momentCgNm[0]! + eR.momentCgNm[0]!,
        eL.momentCgNm[1]! + eR.momentCgNm[1]!,
        eL.momentCgNm[2]! + eR.momentCgNm[2]!
      ];
    };
    const cmds = [
      [eps, 0, 0, 0],
      [0, eps, 0, 0],
      [0, 0, eps, 0],
      [0, 0, 0, eps]
    ];
    for (let col = 0; col < 4; col++) {
      const p = evalMoments(cmds[col]![0]!, cmds[col]![1]!, cmds[col]![2]!, cmds[col]![3]!);
      const m = evalMoments(-cmds[col]![0]!, -cmds[col]![1]!, -cmds[col]![2]!, -cmds[col]![3]!);
      for (let row = 0; row < 3; row++) {
        B[row * 4 + col] = (p[row]! - m[row]!) / (2 * eps);
      }
    }
    const eff = analyzeControlEffectiveness(B, 3, 4);
    expect(eff.rank).toBe(3);
  });

  it('3. su35_illustrative trims cleanly at M=0.35 / 3000m and maintains exact rank-2 32-deg canted nozzle geometry', () => {
    const rt = buildFighterRuntime(
      'assets/airframes/su35_illustrative.json',
      'assets/aerotables/su35_illustrative.json',
      { al41f1s_canted: 'assets/engines/al41f1s_canted.json' }
    );

    const res = trimAndLinearizeFighter(rt, 0.35, 3000);
    expect(res.trim.converged).toBe(true);
    expect(res.trim.maxAbsResidual).toBeLessThan(1e-6);
    expect(res.activeFidelity).toBe('illustrative');

    // 验证 JSON 资产实例化后的双发外倾 32° 单平面喷口：控制效能矩阵严格秩为 2，差动 Mz/Mx 匹配解析几何
    const cg = createVec3(0, 0, 0);
    const thrustEach = 100000;
    const B = new Float64Array(3 * 2);
    const eps = 1e-5;
    const evalL = createTvcNozzleEvaluation();
    const evalR = createTvcNozzleEvaluation();
    const evalM = (dL: number, dR: number) => {
      const eL = rt.units[0]!.nozzle.evaluateInPlace(thrustEach, new Float64Array([dL]), cg, evalL);
      const eR = rt.units[1]!.nozzle.evaluateInPlace(thrustEach, new Float64Array([dR]), cg, evalR);
      return [
        eL.momentCgNm[0]! + eR.momentCgNm[0]!,
        eL.momentCgNm[1]! + eR.momentCgNm[1]!,
        eL.momentCgNm[2]! + eR.momentCgNm[2]!
      ];
    };
    const pL = evalM(eps, 0);
    const mL = evalM(-eps, 0);
    const pR = evalM(0, eps);
    const mR = evalM(0, -eps);
    for (let row = 0; row < 3; row++) {
      B[row * 2 + 0] = (pL[row]! - mL[row]!) / (2 * eps);
      B[row * 2 + 1] = (pR[row]! - mR[row]!) / (2 * eps);
    }
    const eff = analyzeControlEffectiveness(B, 3, 2);
    expect(eff.rank).toBe(2);

    // 差动偏转：deltaL = +10 deg, deltaR = -10 deg
    const diff = evalM(10 * DEG2RAD, -10 * DEG2RAD);
    const cant = 32 * DEG2RAD;
    // 左发 hinge=[-6.20, -1.15, 0.08], 右发 hinge=[-6.20, +1.15, 0.08]
    // 理论偏航/滚转比 |Mz / Mx| = |x_h * sin(32°)| / |y_h * cos(32°) - z_h * sin(32°)|
    const expectedRatio =
      (6.2 * Math.sin(cant)) / (1.15 * Math.cos(cant) + 0.08 * Math.sin(cant));
    const measuredRatio = Math.abs(diff[2]! / diff[0]!);
    expect(Math.abs(measuredRatio - expectedRatio) / expectedRatio).toBeLessThan(1e-7);
  });

  it('4. Generic supersonic test vehicles pass back-pressure, burnout zero-vane, power-off base drag, and Jorgensen checks', () => {
    // 4a. 近距燃气舵验证弹
    const sr = buildVehiclePhysicsComponents(
      loadJson('assets/vehicles/generic_sr_tvc_vehicle.json'),
      loadJson('assets/engines/sr_tvc_motor.json')
    );
    const cg = createVec3(0, 0, 0);
    const atm15km = evaluateISA1976(15000, createAtmosphereSample());
    const rocketRes = createSolidRocketEvalResult();
    sr.motor.evaluateInPlace(
      {
        ignited: true,
        burnElapsedSec: 1.0,
        remainingPropellantKg: 18.0,
        ambientPressurePa: atm15km.pressurePa,
        cgM: cg
      },
      rocketRes
    );
    const expectedBackP = (101325 - atm15km.pressurePa) * sr.engineAsset.Ae;
    expect(Math.abs(rocketRes.backPressureDeltaN - expectedBackP)).toBeLessThan(1e-9);

    // 燃气舵熄火瞬间满偏侧力严格为 0
    const vaneEval = createJetVanesEvaluation(4);
    const fullDefl = new Float64Array([20 * DEG2RAD, 20 * DEG2RAD, 20 * DEG2RAD, 20 * DEG2RAD]);
    sr.jetVanes!.evaluateInPlace(rocketRes.thrustN, fullDefl, cg, vaneEval);
    expect(Math.hypot(vaneEval.vaneSideForceBodyN[1]!, vaneEval.vaneSideForceBodyN[2]!)).toBeGreaterThan(2000);

    sr.motor.evaluateInPlace(
      {
        ignited: true,
        burnElapsedSec: 5.0,
        remainingPropellantKg: 0,
        ambientPressurePa: atm15km.pressurePa,
        cgM: cg
      },
      rocketRes
    );
    expect(rocketRes.thrustN).toBe(0);
    sr.jetVanes!.evaluateInPlace(rocketRes.thrustN, fullDefl, cg, vaneEval);
    expect(vaneEval.vaneSideForceBodyN[0]).toBe(0);
    expect(vaneEval.vaneSideForceBodyN[1]).toBe(0);
    expect(vaneEval.vaneSideForceBodyN[2]).toBe(0);
    expect(vaneEval.totalMomentCgNm[0]).toBe(0);
    expect(vaneEval.totalMomentCgNm[1]).toBe(0);
    expect(vaneEval.totalMomentCgNm[2]).toBe(0);

    // 4b. 中距滑翔验证弹：验证 power-off 底阻严格大于 power-on 与 30° 迎角 Jorgensen 气动特征
    const mr = buildVehiclePhysicsComponents(
      loadJson('assets/vehicles/generic_mr_glide_vehicle.json'),
      loadJson('assets/engines/mr_glide_motor.json')
    );
    const inp = createAeroEvalInput();
    const lOn = createAeroTelemetryLedger();
    const lOff = createAeroTelemetryLedger();
    inp.airspeedMS = 600;
    inp.mach = 2.0;
    inp.alphaRad = 0;
    inp.densityKgM3 = 0.4;
    inp.powerOn = true;
    mr.aeroEngine.evaluate(inp, lOn);
    inp.powerOn = false;
    mr.aeroEngine.evaluate(inp, lOff);
    expect(-lOff.totalCoeffs.cx).toBeGreaterThan(-lOn.totalCoeffs.cx);

    // 30° 迎角 Jorgensen 弹体法向力贡献核验
    const cnBody30 = computeJorgensenBodyNormalForce(
      30 * DEG2RAD,
      2.0,
      mr.vehicle.slenderBodyAero.baseAreaM2 / mr.vehicle.slenderBodyAero.refAreaM2,
      mr.vehicle.slenderBodyAero.planformAreaM2 / mr.vehicle.slenderBodyAero.refAreaM2,
      mr.vehicle.slenderBodyAero.etaCrossflow
    );
    inp.alphaRad = 30 * DEG2RAD;
    mr.aeroEngine.evaluate(inp, lOff);
    // 含弹翼后总法向力 -CZ 应严格大于纯弹体 Jorgensen 贡献
    expect(-lOff.totalCoeffs.cz).toBeGreaterThan(cnBody30);
  });
});
