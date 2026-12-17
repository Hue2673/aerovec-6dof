/**
 * 三维解析超声速机翼模型 + 细长体完整 Jorgensen (1977) + Nielsen 干扰模型。
 *
 * 严格遵循实施计划 4.3 节：
 * 1. 三维机翼（WingSupersonicAnalytical）：
 *    - 亚声速 (M <= 0.85)：Helmbold / DATCOM 三维有限展弦比公式；
 *    - 跨声速 (0.85 < M < 1.2)：Hermite 平滑衔接波阻峰与气动中心后移；
 *    - 超声速 (M >= 1.2)：带翼尖修正的三维超声速升力线 4/beta * (1 - 1/(2*A*beta)) 配合后掠修正。
 * 2. 细长体（SlenderBodyJorgensenModel）：
 *    - 完整 Jorgensen 法向力：
 *      CN_body = (Ab / Ar) * sin(2*alpha) * cos(alpha/2) + eta * Cdc(M * sin(alpha)) * (Ap / Ar) * sin^2(alpha)
 *    - 弹翼/舵面叠加 Nielsen 干扰因子 K_W(B), K_B(W)；
 *    - 统一在 FRD 体轴输出 C_A、C_N（不叠额外 C_D 表），且 C_A(M) 区分 power-on 与 power-off 底阻曲线。
 */

import { createHuntCursor, interp1D, smoothstep01, type HuntCursor } from '../math/interp.js';
import {
  type AeroEvalInput,
  type AeroSubModel,
  type BodyAeroCoeffs,
  type FidelityTag,
  type ReferenceGeometry
} from './types.js';

export interface WingAnalyticalParams {
  /** 机翼展弦比 AR */
  readonly aspectRatio: number;
  /** 半弦线后掠角 Λ_{c/2} (rad) */
  readonly halfChordSweepRad: number;
  /** 翼型相对厚度 t/c */
  readonly thicknessRatio: number;
  /** 零升阻力系数 CD0_sub */
  readonly cd0Subsonic: number;
  /** 跨声速波阻峰增量 ΔCD_wave_peak */
  readonly waveDragPeak: number;
  /** 奥斯瓦尔德效率因子 e */
  readonly oswaldE: number;
}

/**
 * 计算三维机翼升力线斜率 CL_alpha (1/rad)，全马赫数平滑连续。
 */
export function compute3DWingLiftSlope(mach: number, params: WingAnalyticalParams): number {
  const A = params.aspectRatio;
  const tanSweep = Math.tan(params.halfChordSweepRad);

  const subsonicSlope = (m: number): number => {
    const beta2 = Math.max(1 - m * m, 1e-4);
    const kTerm = 1 + (tanSweep * tanSweep) / beta2;
    return (2 * Math.PI * A) / (2 + Math.sqrt(4 + A * A * beta2 * kTerm));
  };

  const supersonicSlope = (m: number): number => {
    const beta = Math.sqrt(Math.max(m * m - 1, 1e-4));
    // 三维矩形翼超声速升力线带翼尖修正：4/beta * (1 - 1/(2*A*beta))，并叠加后掠折减
    const tipFactor = Math.max(0.25, 1 - 1 / (2 * A * beta));
    const sweepFactor = 1 / Math.sqrt(1 + 0.35 * tanSweep * tanSweep);
    return (4 / beta) * tipFactor * sweepFactor;
  };

  if (mach <= 0.85) {
    return subsonicSlope(mach);
  }
  if (mach >= 1.2) {
    return supersonicSlope(mach);
  }
  const u = smoothstep01((mach - 0.85) / (1.2 - 0.85));
  const cSub = subsonicSlope(0.85);
  const cSup = supersonicSlope(1.2);
  // 跨声速声障附近小幅隆起平滑衔接
  const transonicBump = 0.08 * Math.sin(Math.PI * u) * Math.min(cSub, cSup);
  return cSub * (1 - u) + cSup * u + transonicBump;
}

/**
 * 计算三维机翼零升阻力系数 CD0(M)（含跨声速波阻峰与超声速衰减）。
 */
export function compute3DWingZeroLiftDrag(mach: number, params: WingAnalyticalParams): number {
  if (mach <= 0.78) {
    return params.cd0Subsonic;
  }
  if (mach <= 1.05) {
    const u = smoothstep01((mach - 0.78) / (1.05 - 0.78));
    return params.cd0Subsonic + params.waveDragPeak * u;
  }
  // 超声速波阻随 M 缓慢衰减（Sears-Haack / Busemann 趋势）
  const decay = 1 / Math.pow(mach / 1.05, 0.55);
  return params.cd0Subsonic + params.waveDragPeak * (0.45 + 0.55 * decay);
}

/**
 * 气动中心随马赫数后移量 Δx_ac / cbar（亚声速 0 -> 超声速 +0.20 弦长）。
 */
export function computeAerodynamicCenterShift(mach: number): number {
  if (mach <= 0.85) return 0;
  if (mach >= 1.25) return 0.2;
  return 0.2 * smoothstep01((mach - 0.85) / 0.4);
}

/**
 * 圆柱横流阻力系数 C_dc(M_c)，其中 M_c = M * sin(|alpha|)（Jorgensen 1977 NASA TR R-474 经验曲线）。
 */
const CDC_MC_GRID = new Float64Array([0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 3.0, 5.0]);
const CDC_VALUES = new Float64Array([1.2, 1.2, 1.32, 1.55, 1.72, 1.68, 1.5, 1.38, 1.28, 1.22]);

export function evaluateCrossflowDragCoeff(crossflowMach: number, cursor?: HuntCursor): number {
  return interp1D(CDC_MC_GRID, CDC_VALUES, Math.abs(crossflowMach), cursor, 0);
}

export interface SlenderBodyJorgensenConfig {
  readonly fidelity?: FidelityTag;
  readonly geometry: ReferenceGeometry;
  /** 弹底截面积 A_b (m^2) */
  readonly baseAreaM2: number;
  /** 参考面积 A_r (m^2)（通常等于 π d^2 / 4） */
  readonly refAreaM2: number;
  /** 弹体侧视投影面积 A_p (m^2) */
  readonly planformAreaM2: number;
  /** 有限长圆柱横流比例因子 η (典型值 0.60 ~ 0.75) */
  readonly etaCrossflow: number;
  /** 弹体压心相对 momentRef 的 X 坐标 (m)（负值表示在参考点后方） */
  readonly bodyCpFromRefM: number;
  /** 弹翼/尾翼组参数（叠加 Nielsen 干扰因子） */
  readonly finSet?: {
    /** 单组两片暴露翼面积之和 S_w (m^2) */
    readonly exposedAreaM2: number;
    /** 暴露翼展弦比 AR_w */
    readonly aspectRatio: number;
    /** 翼面半弦后掠角 (rad) */
    readonly halfChordSweepRad: number;
    /** 翼组压心相对 momentRef 的 X 坐标 (m) */
    readonly cpFromRefM: number;
    /** Nielsen 弹体对翼干扰因子 K_W(B) (典型 1.15 ~ 1.45) */
    readonly kWingOnBody: number;
    /** Nielsen 翼对弹体干扰因子 K_B(W) (典型 0.25 ~ 0.55) */
    readonly kBodyOnWing: number;
    /** 舵面偏转干扰因子 k_W(B) + k_B(W) */
    readonly kControlTotal: number;
    /** 舵效俯仰/偏航/滚转力臂及效率 */
    readonly finControlAreaRatio: number;
    readonly rollMomentArmM: number;
  };
  /** 马赫数网格（用于 power-on / power-off 双轴向力系数 C_A(M) 表） */
  readonly machGrid: Float64Array;
  /** 发动机工作时轴向阻力系数 C_A,on(M) > 0 */
  readonly caPowerOn: Float64Array;
  /** 发动机停车滑翔时轴向阻力系数 C_A,off(M) > C_A,on(M)（含底部阻力） */
  readonly caPowerOff: Float64Array;
  /** 旋转阻尼系数（均在体轴下，按 d / (2 max(V, vMin)) 无量纲化） */
  readonly clp: number;
  readonly cmq: number;
  readonly cnr: number;
  readonly vMinMS: number;
}

/**
 * 纯 Jorgensen 细长弹体法向力解析公式（便于单测直接对比理论值）：
 * CN_body = (Ab / Ar) * sin(2*alpha) * cos(alpha/2) + eta * Cdc(M*sin(alpha)) * (Ap / Ar) * sin^2(alpha)
 */
export function computeJorgensenBodyNormalForce(
  alphaRad: number,
  mach: number,
  abOverAr: number,
  apOverAr: number,
  eta: number,
  cdcCursor?: HuntCursor
): number {
  const aAbs = Math.abs(alphaRad);
  if (aAbs < 1e-12) return 0;
  const sgn = alphaRad >= 0 ? 1 : -1;
  const sinA = Math.sin(aAbs);
  const potentialTerm = abOverAr * Math.sin(2 * aAbs) * Math.cos(0.5 * aAbs);
  const cdc = evaluateCrossflowDragCoeff(mach * sinA, cdcCursor);
  const viscousTerm = eta * cdc * apOverAr * sinA * sinA;
  return sgn * (potentialTerm + viscousTerm);
}

/**
 * 细长超声速飞行器完整 Jorgensen + Nielsen 气动模型。
 * 统一在 FRD 体轴下直接输出 C_X = -C_A, C_Z = -C_N_pitch, C_Y = -C_N_yaw（不叠加额外 C_D 表）。
 */
export class SlenderBodyJorgensenModel implements AeroSubModel {
  public readonly fidelity: FidelityTag;
  private readonly cfg: SlenderBodyJorgensenConfig;
  private readonly cdcCursor = createHuntCursor(1);
  private readonly caCursor = createHuntCursor(1);

  constructor(config: SlenderBodyJorgensenConfig) {
    this.fidelity = config.fidelity ?? 'illustrative';
    this.cfg = config;
  }

  public evaluateBodyCoeffs(input: AeroEvalInput, out: BodyAeroCoeffs): void {
    const cfg = this.cfg;
    const Ar = cfg.refAreaM2;
    const abOverAr = cfg.baseAreaM2 / Ar;
    const apOverAr = cfg.planformAreaM2 / Ar;
    const refLen = cfg.geometry.refDiameterM ?? cfg.geometry.meanChordM;
    const refSpan = cfg.geometry.wingSpanM;

    // 1. 轴向力系数 C_A(M)：区分发动机工作（power-on）与停车滑翔（power-off 底阻）
    const caTable = input.powerOn ? cfg.caPowerOn : cfg.caPowerOff;
    const ca0 = interp1D(cfg.machGrid, caTable, input.mach, this.caCursor, 0);
    // 大攻角下轴向力按 cos^2(alpha_total) 修正，体轴 CX = -CA（绝不叠额外 CD 表）
    const sinAlpha = Math.sin(input.alphaRad);
    const cosAlpha = Math.cos(input.alphaRad);
    const sinBeta = Math.sin(input.betaRad);
    const cosBeta = Math.cos(input.betaRad);
    const cosTotal = Math.max(-1, Math.min(1, cosAlpha * cosBeta));
    const alphaTotal = Math.acos(cosTotal);

    const cx = -ca0 * Math.cos(alphaTotal);

    // 2. 弹体总法向力（完整 Jorgensen 1977）并分解至俯仰(-Z)与偏航(-Y)平面
    const cnBodyTotal = computeJorgensenBodyNormalForce(
      alphaTotal,
      input.mach,
      abOverAr,
      apOverAr,
      cfg.etaCrossflow,
      this.cdcCursor
    );

    // 气流迎角平面方向余弦（机体系速度 u,v,w 的横向分量）
    const wUnit = sinAlpha * cosBeta;
    const vUnit = sinBeta;
    const crossMag = Math.hypot(wUnit, vUnit);
    const dirZ = crossMag > 1e-12 ? wUnit / crossMag : 0;
    const dirY = crossMag > 1e-12 ? vUnit / crossMag : 0;

    let czBody = -cnBodyTotal * dirZ;
    let cyBody = -cnBodyTotal * dirY;

    // 弹体力矩（绕 momentRef，力臂 x = bodyCpFromRefM）：
    // M_y = -x * F_z -> Cm = -(x / refLen) * CZ；M_z = +x * F_y -> Cn = +(x / refSpan) * CY
    let cm = -(cfg.bodyCpFromRefM / refLen) * czBody;
    let cn = (cfg.bodyCpFromRefM / refSpan) * cyBody;
    let cl = 0;

    let czFin = 0;
    let cyFin = 0;

    // 3. 弹翼/尾翼与 Nielsen 干扰因子 K_W(B) + K_B(W)
    const fin = cfg.finSet;
    if (fin) {
      const wingSlope = compute3DWingLiftSlope(input.mach, {
        aspectRatio: fin.aspectRatio,
        halfChordSweepRad: fin.halfChordSweepRad,
        thicknessRatio: 0.04,
        cd0Subsonic: 0.01,
        waveDragPeak: 0.02,
        oswaldE: 0.8
      });
      const nielsenBodyWing = fin.kWingOnBody + fin.kBodyOnWing;
      const areaScale = fin.exposedAreaM2 / Ar;

      // 俯仰平面尾翼法向力（大攻角用 sin(2*alpha)/2 平滑失速）+ 升降舵控制力
      const alphaEff = 0.5 * Math.sin(2 * input.alphaRad);
      const betaEff = 0.5 * Math.sin(2 * input.betaRad);

      // 符号约定：deltaE > 0（后缘下偏）-> 尾翼产生向上升力（CZ < 0），因尾翼在参考点后方 (cp < 0) -> 产生负 Cm（低头）！
      const cnFinPitch =
        wingSlope * areaScale * (nielsenBodyWing * alphaEff + fin.kControlTotal * fin.finControlAreaRatio * input.deltaERad);
      // 符号约定：deltaR > 0（后缘左偏）-> 垂尾产生向右侧力（CY > 0），因垂尾在后方 (cp < 0) -> 产生负 Cn（机头左偏）！
      const cyFinYaw =
        wingSlope * areaScale * (-nielsenBodyWing * betaEff + fin.kControlTotal * fin.finControlAreaRatio * input.deltaRRad);

      czFin = -cnFinPitch;
      cyFin = cyFinYaw;

      cm += -(fin.cpFromRefM / refLen) * czFin;
      cn += (fin.cpFromRefM / refSpan) * cyFin;

      // 副翼/差动舵滚转：deltaA > 0 -> Cl > 0（右滚）
      cl +=
        wingSlope *
        areaScale *
        fin.kControlTotal *
        fin.finControlAreaRatio *
        (fin.rollMomentArmM / refSpan) *
        input.deltaARad;
    }

    // 4. 旋转阻尼（低速保护）
    const vEff = Math.max(input.airspeedMS, cfg.vMinMS);
    const inv2V = 0.5 / vEff;
    cl += cfg.clp * input.pRadS * refSpan * inv2V;
    cm += cfg.cmq * input.qRadS * refLen * inv2V;
    cn += cfg.cnr * input.rRadS * refSpan * inv2V;

    out.cx = cx;
    out.cy = cyBody + cyFin;
    out.cz = czBody + czFin;
    out.cl = cl;
    out.cm = cm;
    out.cn = cn;
  }
}
