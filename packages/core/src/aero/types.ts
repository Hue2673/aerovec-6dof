/**
 * 气动子系统公共类型定义与预分配遥测账本。
 *
 * 强制符号约定（signConventions 全资产一致）：
 * - deltaE (升降舵/平尾, rad)：后缘下偏为正 -> 产生负 Cm（低头）
 * - deltaA (副翼, rad)：右副翼后缘上偏（左副翼下偏）为正 -> 产生正 Cl（右滚）
 * - deltaR (方向舵, rad)：后缘左偏为正 -> 产生负 Cn（机头左偏）
 * - 三轴力矩正向遵循 FRD 右手定则：Cl > 0 右滚，Cm > 0 抬头，Cn > 0 右偏
 */

import { createVec3 } from '../math/vec3.js';

export type FidelityTag =
  | 'wind_tunnel'
  | 'synthetic_extension'
  | 'parametric_open'
  | 'illustrative'
  | 'placeholder';

export type AeroAxes = 'body' | 'stability' | 'wind';

export interface ReferenceGeometry {
  /** 参考翼面积 S (m^2) */
  readonly wingAreaM2: number;
  /** 参考翼展 b (m) */
  readonly wingSpanM: number;
  /** 平均气动弦长 cbar (m) */
  readonly meanChordM: number;
  /** 细长体参考直径 d (m)（可选） */
  readonly refDiameterM?: number;
}

export interface ValidityDomain {
  readonly alphaMinRad: number;
  readonly alphaMaxRad: number;
  readonly betaMinRad: number;
  readonly betaMaxRad: number;
  readonly machMin: number;
  readonly machMax: number;
}

export interface TransitionWidths {
  /** 迎角内侧过渡带宽度 Δα_b (rad) */
  readonly dAlphaRad: number;
  /** 侧滑角内侧过渡带宽度 Δβ_b (rad) */
  readonly dBetaRad: number;
  /** 马赫数内侧过渡带宽度 ΔM_b */
  readonly dMach: number;
}

/**
 * 气动计算输入状态（预分配可复用对象，全部 SI 与 FRD 机体系）。
 */
export interface AeroEvalInput {
  /** 真空速 V (m/s)，动压始终使用真实 V */
  airspeedMS: number;
  /** 迎角 α (rad) */
  alphaRad: number;
  /** 侧滑角 β (rad) */
  betaRad: number;
  /** 迎角变化率 α_dot (rad/s) */
  alphaDotRadS: number;
  /** 马赫数 M */
  mach: number;
  /** 空气密度 ρ (kg/m^3) */
  densityKgM3: number;
  /** 离地高度 AGL (m)（用于地面效应） */
  altitudeAglM: number;
  /** FRD 角速度 p, q, r (rad/s) */
  pRadS: number;
  qRadS: number;
  rRadS: number;
  /** 舵面偏角（rad，严格遵循全局 signConventions） */
  deltaERad: number;
  deltaARad: number;
  deltaRRad: number;
  /** 发动机是否正在工作（供细长体 power-on / power-off 双 C_A 曲线切换） */
  powerOn: boolean;
  /** 瞬时质心在结构基准 FRD 中的坐标 [x, y, z] (m) */
  readonly cgM: Float64Array;
}

export function createAeroEvalInput(): AeroEvalInput {
  return {
    airspeedMS: 0,
    alphaRad: 0,
    betaRad: 0,
    alphaDotRadS: 0,
    mach: 0,
    densityKgM3: 1.225,
    altitudeAglM: 1000,
    pRadS: 0,
    qRadS: 0,
    rRadS: 0,
    deltaERad: 0,
    deltaARad: 0,
    deltaRRad: 0,
    powerOn: true,
    cgM: createVec3()
  };
}

/**
 * FRD 体轴气动力与力矩无量纲系数（均已转换至 FRD 体轴与 momentRef）。
 */
export interface BodyAeroCoeffs {
  cx: number;
  cy: number;
  cz: number;
  cl: number;
  cm: number;
  cn: number;
}

export function createBodyAeroCoeffs(): BodyAeroCoeffs {
  return { cx: 0, cy: 0, cz: 0, cl: 0, cm: 0, cn: 0 };
}

export function zeroBodyAeroCoeffs(out: BodyAeroCoeffs): void {
  out.cx = 0;
  out.cy = 0;
  out.cz = 0;
  out.cl = 0;
  out.cm = 0;
  out.cn = 0;
}

/**
 * 气动分项遥测账本（热路径原地更新，供单测、HUD 与示波器直接读取）。
 */
export interface AeroTelemetryLedger {
  /** 真实动压 qbar = 0.5 * rho * V^2 (Pa) */
  dynamicPressurePa: number;
  /** 多维内侧过渡带凸组合总权重 w = w_alpha * w_beta * w_mach ∈ [0, 1] */
  tableWeight: number;
  wAlpha: number;
  wBeta: number;
  wMach: number;
  /** 查表模型是否被实际求值（表外 w === 0 时为 false） */
  tableEvaluated: boolean;
  /** 兜底/解析模型是否被实际求值（表核心区 w === 1 时为 false） */
  fallbackEvaluated: boolean;
  /** 查表模型 FRD 系数 */
  readonly tableCoeffs: BodyAeroCoeffs;
  /** 兜底/解析模型 FRD 系数 */
  readonly fallbackCoeffs: BodyAeroCoeffs;
  /** 凸组合后基础 FRD 系数 */
  readonly blendedCoeffs: BodyAeroCoeffs;
  /** 地面效应增量（稳定轴 ΔCD 与俯仰 ΔCm） */
  groundEffectDeltaCd: number;
  groundEffectDeltaCm: number;
  /** 外挂阻力增量 ΔCD_store */
  storeDragDeltaCd: number;
  /** 最终合成 FRD 系数 */
  readonly totalCoeffs: BodyAeroCoeffs;
  /** FRD 气动合力 F_aero (N) */
  readonly forceBodyN: Float64Array;
  /** 绕 momentRef 的气动力矩 M_ref (N*m) */
  readonly momentRefNm: Float64Array;
  /** 转移至瞬时质心的气动力矩 M_cg (N*m) */
  readonly momentCgNm: Float64Array;
  /** 当前主要生效数据保真度标签 */
  activeFidelity: FidelityTag;
}

export function createAeroTelemetryLedger(): AeroTelemetryLedger {
  return {
    dynamicPressurePa: 0,
    tableWeight: 0,
    wAlpha: 0,
    wBeta: 0,
    wMach: 0,
    tableEvaluated: false,
    fallbackEvaluated: false,
    tableCoeffs: createBodyAeroCoeffs(),
    fallbackCoeffs: createBodyAeroCoeffs(),
    blendedCoeffs: createBodyAeroCoeffs(),
    groundEffectDeltaCd: 0,
    groundEffectDeltaCm: 0,
    storeDragDeltaCd: 0,
    totalCoeffs: createBodyAeroCoeffs(),
    forceBodyN: createVec3(),
    momentRefNm: createVec3(),
    momentCgNm: createVec3(),
    activeFidelity: 'placeholder'
  };
}

/**
 * 气动子模型统一接口（必须原地写入 FRD 体轴与 momentRef 下的 BodyAeroCoeffs）。
 */
export interface AeroSubModel {
  readonly fidelity: FidelityTag;
  evaluateBodyCoeffs(input: AeroEvalInput, out: BodyAeroCoeffs): void;
}
