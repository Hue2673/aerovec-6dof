/**
 * 独立外部校核夹具：Stevens & Lewis F-16 非线性 6-DOF 模型（全链路 SI 国际单位制）。
 *
 * 完整使用 AeroVec-6DOF 自研核心组件（AeroEngine + MassPropertiesModel + SixDofBody +
 * Trimmer + Linearizer），并封装教材自带 F100 简化推力表与简化大气模型（adc，精确转 SI），
 * 用于阶段 2a 外部基准核验（502 ft/s、海平面、x_cg = 0.35 cbar 配平与模态特征值比对）。
 */

import {
  AeroEngine,
  createAeroEvalInput,
  createAeroTelemetryLedger
} from '../../aero/index.js';
import {
  SixDofBody,
  STATE_IDX_OMEGA,
  STATE_IDX_POS,
  STATE_IDX_QUAT,
  STATE_IDX_VEL
} from '../../dynamics/SixDofBody.js';
import { MassPropertiesModel } from '../../mass/MassProperties.js';
import { computeAirData } from '../../math/frames.js';
import { createHuntCursor, interp2D } from '../../math/interp.js';
import { quatFromEulerZYX } from '../../math/quat.js';
import { vec3Set } from '../../math/vec3.js';
import {
  extractSubsystem,
  linearizeSystem,
  solveTrimLM,
  type ComplexNumber,
  type LinearizedSystem,
  type TrimSolverResult
} from '../../tools/index.js';
import { DEG_TO_RAD, FT_TO_M } from '../nasa_tm218675/cases.js';
import {
  createStevensLewisF16TableModel,
  RAD_TO_DEG,
  SL_F16_GEOMETRY,
  SL_F16_INERTIA_SI,
  SL_F16_MASS_KG,
  SL_F16_ROTOR_HX_NMS,
  SL_F16_XCGR,
  SL_GRAVITY_MS2,
  SL_THRUST_ALT_M,
  SL_THRUST_IDLE_N,
  SL_THRUST_MACH,
  SL_THRUST_MAX_N,
  SL_THRUST_MIL_N
} from './f16TablesSI.js';

/** 教材 Table 3.6-2 基准真值（502 ft/s, sea level, xcg = 0.35 cbar） */
export const SL_BENCHMARK_502_SL_035 = {
  airspeedMS: 502.0 * FT_TO_M, // 153.0096 m/s
  altitudeM: 0.0,
  xcgFraction: 0.35,
  expectedTrim: {
    throttle: 0.1385,
    throttleTol: 0.002,
    elevatorDeg: -0.759,
    elevatorDegTol: 0.02,
    alphaDeg: 2.11,
    alphaDegTol: 0.01
  },
  /**
   * 教材模型在 502 ft/s, h = 0, xcg = 0.35 cbar 下的精确线性化特征值：
   * - 纵向 4 态 [VT, alpha, theta, q]：放宽静稳定下短周期分裂为一对实根（-1.9116 与 +0.09755），
   *   长周期为共轭复对（-0.1507 ± 0.1153j）；
   * - 横航向 4 态 [beta, phi, p, r]：滚转收敛（-3.6147）、荷兰滚（-0.4236 ± 3.0638j）、螺旋（-0.01433）。
   */
  expectedLonEigenvalues: [
    { re: -1.9116, im: 0 },
    { re: -0.15069, im: 0.11533 },
    { re: -0.15069, im: -0.11533 },
    { re: 0.09755, im: 0 }
  ] as readonly ComplexNumber[],
  expectedLatEigenvalues: [
    { re: -3.6147, im: 0 },
    { re: -0.42355, im: 3.0638 },
    { re: -0.42355, im: -3.0638 },
    { re: -0.014328, im: 0 }
  ] as readonly ComplexNumber[]
};

export interface SlControlInput {
  /** 油门 [0, 1] */
  throttle: number;
  /** 升降舵 (rad)，正为后缘下偏（低头） */
  deltaERad: number;
  /** 副翼 (rad)，正为右副翼上偏（右滚） */
  deltaARad: number;
  /** 方向舵 (rad)，正为后缘左偏（左偏） */
  deltaRRad: number;
}

/**
 * Stevens & Lewis 教材自带简化大气（adc）转换至 SI：
 * - R0 = 2.377e-3 slug/ft^3 = 1.2250425 kg/m^3
 * - Tfac = 1 - 0.703e-5 * alt_ft
 * - a_ft_s = sqrt(1.4 * 1716.3 * T_R)
 */
export function evaluateStevensLewisAtmoSI(altitudeM: number): {
  densityKgM3: number;
  speedOfSoundMS: number;
} {
  const altFt = altitudeM / FT_TO_M;
  const tfac = 1 - 0.703e-5 * altFt;
  const tempR = altFt > 35000 ? 390.0 : 519.0 * tfac;
  const rhoSlugFt3 = 2.377e-3 * Math.pow(tfac, 4.14);
  const densityKgM3 = rhoSlugFt3 * 515.3788183931961; // slug/ft^3 -> kg/m^3
  const speedOfSoundMS = Math.sqrt(1.4 * 1716.3 * tempR) * FT_TO_M;
  return { densityKgM3, speedOfSoundMS };
}

/** Stevens & Lewis 油门到稳态功率档位映射 tgear(throttle) ∈ [0, 100] */
export function evaluateStevensLewisTgear(throttle: number): number {
  return throttle < 0.77 ? 64.94 * throttle : 217.38 * throttle - 117.38;
}

/**
 * Stevens & Lewis F-16 SI 夹具类（基于 AeroEngine + MassPropertiesModel + SixDofBody）。
 */
export class StevensLewisF16Fixture {
  public readonly xcgFraction: number;
  public readonly massModel: MassPropertiesModel;
  public readonly aeroEngine: AeroEngine;
  public readonly body: SixDofBody<SlControlInput>;

  private readonly aeroIn = createAeroEvalInput();
  private readonly aeroLedger = createAeroTelemetryLedger();
  private readonly airData = { airspeed: 0, alpha: 0, beta: 0 };
  private readonly thrustCursor = createHuntCursor(2);
  private readonly bodyState: Float64Array;
  private readonly bodyDeriv: Float64Array;

  constructor(xcgFraction = SL_F16_XCGR) {
    this.xcgFraction = xcgFraction;

    // 结构基准原点取在平均气动弦前缘（LEMAC），沿 -X 向后量度 %MAC：
    // r_ref = [-xcgr * cbar, 0, 0], r_cg = [-xcg * cbar, 0, 0]
    // 于是 r_ref - r_cg = [(xcg - xcgr) * cbar, 0, 0]，自动经 AeroEngine 产生精确 ΔCm = Cz*(xcgr - xcg)
    const cgX = -xcgFraction * SL_F16_GEOMETRY.meanChordM;
    const refX = -SL_F16_XCGR * SL_F16_GEOMETRY.meanChordM;

    this.massModel = new MassPropertiesModel({
      airframe: {
        id: 'sl_f16_airframe',
        massKg: SL_F16_MASS_KG,
        positionM: [cgX, 0, 0],
        inertia: SL_F16_INERTIA_SI
      },
      variableMasses: []
    });

    this.aeroEngine = new AeroEngine({
      geometry: SL_F16_GEOMETRY,
      momentRefM: [refX, 0, 0],
      primaryModel: createStevensLewisF16TableModel()
    });

    this.body = new SixDofBody<SlControlInput>(this.massModel);
    this.bodyState = this.body.createState();
    this.bodyDeriv = new Float64Array(this.body.stateDim);
  }

  public evaluateThrustN(throttle: number, altitudeM: number, mach: number): number {
    const power = evaluateStevensLewisTgear(throttle);
    const tidl = interp2D(SL_THRUST_ALT_M, SL_THRUST_MACH, SL_THRUST_IDLE_N, altitudeM, mach, this.thrustCursor, 0);
    const tmil = interp2D(SL_THRUST_ALT_M, SL_THRUST_MACH, SL_THRUST_MIL_N, altitudeM, mach, this.thrustCursor, 0);
    const tmax = interp2D(SL_THRUST_ALT_M, SL_THRUST_MACH, SL_THRUST_MAX_N, altitudeM, mach, this.thrustCursor, 0);
    return power < 50
      ? tidl + (tmil - tidl) * power * 0.02
      : tmil + (tmax - tmil) * (power - 50) * 0.02;
  }

  /**
   * 评估 8 维飞行力学状态 [VT, alpha, theta, q, beta, phi, p, r] 在给定高度与输入下的时间导数。
   * 所有气动力/力矩转移与刚体 6-DOF 方程均通过 AeroEngine 与 SixDofBody 完整计算。
   */
  public evaluateWindEuler8StateDerivative(
    x8: Float64Array,
    u4: Float64Array,
    altitudeM: number,
    outX8Dot: Float64Array
  ): void {
    const VT = x8[0]!;
    const alpha = x8[1]!;
    const theta = x8[2]!;
    const qRate = x8[3]!;
    const beta = x8[4]!;
    const phi = x8[5]!;
    const pRate = x8[6]!;
    const rRate = x8[7]!;

    const ctrl: SlControlInput = {
      throttle: u4[0]!,
      deltaERad: u4[1]!,
      deltaARad: u4[2]!,
      deltaRRad: u4[3]!
    };

    const ca = Math.cos(alpha);
    const sa = Math.sin(alpha);
    const cb = Math.cos(beta);
    const sb = Math.sin(beta);

    const u = VT * ca * cb;
    const v = VT * sb;
    const w = VT * sa * cb;

    this.bodyState.fill(0);
    this.bodyState[STATE_IDX_POS + 2] = -altitudeM;
    quatFromEulerZYX(this.bodyState, phi, theta, 0, STATE_IDX_QUAT);
    this.bodyState[STATE_IDX_VEL] = u;
    this.bodyState[STATE_IDX_VEL + 1] = v;
    this.bodyState[STATE_IDX_VEL + 2] = w;
    this.bodyState[STATE_IDX_OMEGA] = pRate;
    this.bodyState[STATE_IDX_OMEGA + 1] = qRate;
    this.bodyState[STATE_IDX_OMEGA + 2] = rRate;

    // 注意：使用教材 gravity g = 32.17 ft/s^2 = 9.805416 m/s^2，故传入 zero 后在载荷中显式加教材重力
    const gDiff = SL_GRAVITY_MS2;
    const sth = Math.sin(theta);
    const cth = Math.cos(theta);
    const sph = Math.sin(phi);
    const cph = Math.cos(phi);

    this.body.computeDerivative(0, this.bodyState, this.bodyDeriv, {
      gravityMode: 'zero',
      discreteCtx: ctrl,
      evaluator: (_t, st, mass, c, outLoads) => {
        computeAirData(this.airData, st, STATE_IDX_VEL);
        const h = -st[STATE_IDX_POS + 2]!;
        const atmo = evaluateStevensLewisAtmoSI(h);
        const mach = this.airData.airspeed / atmo.speedOfSoundMS;

        this.aeroIn.airspeedMS = this.airData.airspeed;
        this.aeroIn.alphaRad = this.airData.alpha;
        this.aeroIn.betaRad = this.airData.beta;
        this.aeroIn.alphaDotRadS = 0;
        this.aeroIn.mach = mach;
        this.aeroIn.densityKgM3 = atmo.densityKgM3;
        this.aeroIn.altitudeAglM = Math.max(h, 1000); // 基准模型不含地面效应
        this.aeroIn.pRadS = st[STATE_IDX_OMEGA]!;
        this.aeroIn.qRadS = st[STATE_IDX_OMEGA + 1]!;
        this.aeroIn.rRadS = st[STATE_IDX_OMEGA + 2]!;
        this.aeroIn.deltaERad = c.deltaERad;
        this.aeroIn.deltaARad = c.deltaARad;
        this.aeroIn.deltaRRad = c.deltaRRad;
        this.aeroIn.powerOn = true;
        this.aeroIn.cgM[0] = mass.cgM[0]!;
        this.aeroIn.cgM[1] = mass.cgM[1]!;
        this.aeroIn.cgM[2] = mass.cgM[2]!;

        this.aeroEngine.evaluate(this.aeroIn, this.aeroLedger);

        const thrustN = this.evaluateThrustN(c.throttle, h, mach);

        // 教材重力 g = 32.17 ft/s^2 投影到机体系
        const gx = -mass.totalMassKg * gDiff * sth;
        const gy = mass.totalMassKg * gDiff * cth * sph;
        const gz = mass.totalMassKg * gDiff * cth * cph;

        outLoads.forceBodyN[0] = this.aeroLedger.forceBodyN[0]! + thrustN + gx;
        outLoads.forceBodyN[1] = this.aeroLedger.forceBodyN[1]! + gy;
        outLoads.forceBodyN[2] = this.aeroLedger.forceBodyN[2]! + gz;

        outLoads.momentCgNm[0] = this.aeroLedger.momentCgNm[0]!;
        outLoads.momentCgNm[1] = this.aeroLedger.momentCgNm[1]!;
        outLoads.momentCgNm[2] = this.aeroLedger.momentCgNm[2]!;

        // 教材引擎转子角动量 H_rotor = [+hx, 0, 0]
        vec3Set(outLoads.rotorAngularMomentumNms, SL_F16_ROTOR_HX_NMS, 0, 0);
      }
    });

    const uDot = this.bodyDeriv[STATE_IDX_VEL]!;
    const vDot = this.bodyDeriv[STATE_IDX_VEL + 1]!;
    const wDot = this.bodyDeriv[STATE_IDX_VEL + 2]!;
    const uw2 = u * u + w * w;

    const vtDot = (u * uDot + v * vDot + w * wDot) / VT;
    const alphaDot = (u * wDot - w * uDot) / uw2;
    const betaDot = ((VT * vDot - v * vtDot) * cb) / uw2;

    const thetaDot = qRate * cph - rRate * sph;
    const phiDot = pRate + Math.tan(theta) * (qRate * sph + rRate * cph);

    outX8Dot[0] = vtDot;
    outX8Dot[1] = alphaDot;
    outX8Dot[2] = thetaDot;
    outX8Dot[3] = this.bodyDeriv[STATE_IDX_OMEGA + 1]!; // q_dot
    outX8Dot[4] = betaDot;
    outX8Dot[5] = phiDot;
    outX8Dot[6] = this.bodyDeriv[STATE_IDX_OMEGA]!; // p_dot
    outX8Dot[7] = this.bodyDeriv[STATE_IDX_OMEGA + 2]!; // r_dot
  }

  /**
   * 求解定直平飞配平点（未知量 z = [throttle, deltaE_rad, alpha_rad]）。
   */
  public trimLevelFlight(
    airspeedMS: number,
    altitudeM: number
  ): {
    trimResult: TrimSolverResult;
    throttle: number;
    elevatorDeg: number;
    alphaDeg: number;
    xTrim8: Float64Array;
    uTrim4: Float64Array;
  } {
    const xTmp = new Float64Array(8);
    const uTmp = new Float64Array(4);
    const xDotTmp = new Float64Array(8);

    const trimResult = solveTrimLM(
      (z, outRes) => {
        const throttle = z[0]!;
        const deltaERad = z[1]!;
        const alphaRad = z[2]!;

        xTmp.fill(0);
        xTmp[0] = airspeedMS;
        xTmp[1] = alphaRad;
        xTmp[2] = alphaRad; // 定直平飞 gamma = 0 => theta = alpha
        uTmp[0] = throttle;
        uTmp[1] = deltaERad;
        uTmp[2] = 0;
        uTmp[3] = 0;

        this.evaluateWindEuler8StateDerivative(xTmp, uTmp, altitudeM, xDotTmp);

        // 归一化残差：[VT_dot / g, alpha_dot, q_dot]
        outRes[0] = xDotTmp[0]! / SL_GRAVITY_MS2;
        outRes[1] = xDotTmp[1]!;
        outRes[2] = xDotTmp[3]!;
      },
      {
        initialGuess: [0.2, -0.02, 0.04],
        residualDim: 3,
        lowerBounds: [0.0, -25 * DEG_TO_RAD, -10 * DEG_TO_RAD],
        upperBounds: [1.0, 25 * DEG_TO_RAD, 45 * DEG_TO_RAD],
        tolerance: 1e-11,
        maxIterations: 60
      }
    );

    const throttle = trimResult.solution[0]!;
    const deltaERad = trimResult.solution[1]!;
    const alphaRad = trimResult.solution[2]!;

    const xTrim8 = new Float64Array([airspeedMS, alphaRad, alphaRad, 0, 0, 0, 0, 0]);
    const uTrim4 = new Float64Array([throttle, deltaERad, 0, 0]);

    return {
      trimResult,
      throttle,
      elevatorDeg: deltaERad * RAD_TO_DEG,
      alphaDeg: alphaRad * RAD_TO_DEG,
      xTrim8,
      uTrim4
    };
  }

  /**
   * 在给定配平点执行有限差分线性化，分别输出全 8 态、纵向 4 态与横航向 4 态线性系统与模态特征值。
   */
  public linearizeAtTrim(
    xTrim8: Float64Array,
    uTrim4: Float64Array,
    altitudeM: number
  ): {
    full: LinearizedSystem;
    longitudinal: LinearizedSystem;
    lateral: LinearizedSystem;
  } {
    const full = linearizeSystem(
      (x, u, outXDot) => this.evaluateWindEuler8StateDerivative(x, u, altitudeM, outXDot),
      {
        xTrim: xTrim8,
        uTrim: uTrim4,
        stateNames: ['VT', 'alpha', 'theta', 'q', 'beta', 'phi', 'p', 'r'],
        inputNames: ['throttle', 'deltaE', 'deltaA', 'deltaR'],
        stateSteps: [1e-3, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5],
        inputSteps: [1e-5, 1e-5, 1e-5, 1e-5]
      }
    );

    const longitudinal = extractSubsystem(
      full,
      ['VT', 'alpha', 'theta', 'q'],
      ['throttle', 'deltaE']
    );
    const lateral = extractSubsystem(
      full,
      ['beta', 'phi', 'p', 'r'],
      ['deltaA', 'deltaR']
    );

    return { full, longitudinal, lateral };
  }
}
