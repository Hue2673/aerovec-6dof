/**
 * Stevens & Lewis (Aircraft Control and Simulation, Appendix A) / NASA TP-1538 (Nguyen et al. 1979)
 * 公开 F-16 低速风洞数据表（精确转换至 SI 国际单位制与 AeroVec-6DOF signConventions）。
 *
 * 数据出处与合规声明：
 * - 原始气动风洞数据源自美国政府公共领域报告 NASA Technical Paper 1538 (1979) 及
 *   Stevens & Lewis《Aircraft Control and Simulation》Appendix A 公开基准表；
 * - 交叉核对自 Purdue 大学 BSD-3-Clause 公开基准仓库 jgoppert/casadi_f16 (f16.py,
 *   SHA-256: e47b3231bc547791467d999fc7fbd670ef000c015786a7f70ddaf6445a57212c)；
 * - 仅用于独立外部校核夹具 fixtures/stevens_lewis/，所有物理运算逻辑均独立编写；
 * - 符号对齐：NASA TP-1538 / S&L 原始正副翼为右副翼下偏（负 Cl），此处已严格转换为
 *   AeroVec-6DOF 全局 signConventions（正 δa 右副翼上偏 -> 正 Cl 右滚）；δe 与 δr 符号本就一致。
 */

import {
  CoupledTableModel,
  type NdAeroTable,
  type ReferenceGeometry
} from '../../aero/index.js';
import {
  DEG_TO_RAD,
  FT_TO_M,
  SLUG_FT2_TO_KG_M2,
  SLUG_TO_KG
} from '../nasa_tm218675/cases.js';

export const RAD_TO_DEG = 180 / Math.PI;
export const LBF_TO_N = 4.4482216152605;
export const SLUG_FT2_PER_S_TO_NMS = SLUG_FT2_TO_KG_M2;

/** Stevens & Lewis F-16 几何与惯量参数（严格换算至 SI） */
export const SL_F16_GEOMETRY: ReferenceGeometry = {
  wingAreaM2: 300.0 * FT_TO_M * FT_TO_M, // 27.870912 m^2
  wingSpanM: 30.0 * FT_TO_M, // 9.144 m
  meanChordM: 11.32 * FT_TO_M // 3.450336 m
};

/** 教材参数：MASS = 20490.446 / 32.17 = 636.94268 slug，g_SL = 32.17 ft/s^2 = 9.805416 m/s^2 */
export const SL_GRAVITY_MS2 = 32.17 * FT_TO_M;
export const SL_F16_MASS_KG = (20490.446 / 32.17) * SLUG_TO_KG;
export const SL_F16_INERTIA_SI = {
  ixx: 9496.0 * SLUG_FT2_TO_KG_M2,
  iyy: 55814.0 * SLUG_FT2_TO_KG_M2,
  izz: 63100.0 * SLUG_FT2_TO_KG_M2,
  ixz: 982.0 * SLUG_FT2_TO_KG_M2
} as const;
export const SL_F16_ROTOR_HX_NMS = 160.0 * SLUG_FT2_PER_S_TO_NMS;
export const SL_F16_XCGR = 0.35;

function degGrid(vals: readonly number[]): Float64Array {
  return Float64Array.from(vals, (d) => d * DEG_TO_RAD);
}

/**
 * 将按 [colIdx][rowIdx] 排布的 2D 表格转置为行主序 [rowIdx * nCol + colIdx] 扁平 Float64Array。
 */
function flattenTransposed(colsByRows: readonly (readonly number[])[], sign = 1): Float64Array {
  const nCol = colsByRows.length;
  const nRow = colsByRows[0]!.length;
  const out = new Float64Array(nRow * nCol);
  for (let r = 0; r < nRow; r++) {
    for (let c = 0; c < nCol; c++) {
      out[r * nCol + c] = colsByRows[c]![r]! * sign;
    }
  }
  return out;
}

const ALPHA_GRID_RAD = degGrid([-10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45]);
const ELEV_GRID_RAD = degGrid([-24, -12, 0, 12, 24]);
const BETA_POS_GRID_RAD = degGrid([0, 5, 10, 15, 20, 25, 30]);
const BETA_FULL_GRID_RAD = degGrid([-30, -20, -10, 0, 10, 20, 30]);

// CX(alpha, elev)
const CX_BY_ELEV = [
  [-0.099, -0.081, -0.081, -0.063, -0.025, 0.044, 0.097, 0.113, 0.145, 0.167, 0.174, 0.166],
  [-0.048, -0.038, -0.040, -0.021, 0.016, 0.083, 0.127, 0.137, 0.162, 0.177, 0.179, 0.167],
  [-0.022, -0.020, -0.021, -0.004, 0.032, 0.094, 0.128, 0.130, 0.154, 0.161, 0.155, 0.138],
  [-0.040, -0.038, -0.039, -0.025, 0.006, 0.062, 0.087, 0.085, 0.100, 0.110, 0.104, 0.091],
  [-0.083, -0.073, -0.076, -0.072, -0.046, 0.012, 0.024, 0.025, 0.043, 0.053, 0.047, 0.040]
];

// CZ0(alpha) * (1 - (beta_deg / 57.3)^2) - 0.19 * (elev_deg / 25)
const CZ0_ALPHA = [
  0.770, 0.241, -0.100, -0.416, -0.731, -1.053, -1.366, -1.646, -1.917, -2.120, -2.248, -2.229
];
// 使用细密 beta 网格以在 beta = 0 附近精确保持 (1 - beta^2) 及其零一阶导数
const CZ_BETA_GRID_DEG = [0, 0.25, 0.5, 1, 2, 5, 10, 15, 20, 25, 30];
const CZ_BETA_GRID_RAD = degGrid(CZ_BETA_GRID_DEG);
const CZ_ALPHA_BETA_VALUES = (() => {
  const nA = ALPHA_GRID_RAD.length;
  const nB = CZ_BETA_GRID_DEG.length;
  const out = new Float64Array(nA * nB);
  for (let i = 0; i < nA; i++) {
    for (let j = 0; j < nB; j++) {
      const bDeg = CZ_BETA_GRID_DEG[j]!;
      const factor = 1 - (bDeg / 57.3) ** 2;
      out[i * nB + j] = CZ0_ALPHA[i]! * factor;
    }
  }
  return out;
})();

// Cm(alpha, elev)
const CM_BY_ELEV = [
  [0.205, 0.168, 0.186, 0.196, 0.213, 0.251, 0.245, 0.238, 0.252, 0.231, 0.198, 0.192],
  [0.081, 0.077, 0.107, 0.110, 0.110, 0.141, 0.127, 0.119, 0.133, 0.108, 0.081, 0.093],
  [-0.046, -0.020, -0.009, -0.005, -0.006, 0.010, 0.006, -0.001, 0.014, 0.000, -0.013, 0.032],
  [-0.174, -0.145, -0.121, -0.127, -0.129, -0.102, -0.097, -0.113, -0.087, -0.084, -0.069, -0.006],
  [-0.259, -0.202, -0.184, -0.193, -0.199, -0.150, -0.160, -0.167, -0.104, -0.076, -0.041, -0.005]
];

// Cl(alpha, |beta|) * sign(beta)
const CL_BY_BETA_POS = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [-0.001, -0.004, -0.008, -0.012, -0.016, -0.019, -0.020, -0.020, -0.015, -0.008, -0.013, -0.015],
  [-0.003, -0.009, -0.017, -0.024, -0.030, -0.034, -0.040, -0.037, -0.016, -0.002, -0.010, -0.019],
  [-0.001, -0.010, -0.020, -0.030, -0.039, -0.044, -0.050, -0.049, -0.023, -0.006, -0.014, -0.027],
  [0.000, -0.010, -0.022, -0.034, -0.047, -0.046, -0.059, -0.061, -0.033, -0.036, -0.035, -0.035],
  [0.007, -0.010, -0.023, -0.034, -0.049, -0.046, -0.068, -0.071, -0.060, -0.058, -0.062, -0.059],
  [0.009, -0.011, -0.023, -0.037, -0.050, -0.047, -0.074, -0.079, -0.091, -0.076, -0.077, -0.076]
];

// Cn(alpha, |beta|) * sign(beta)
const CN_BY_BETA_POS = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0.018, 0.019, 0.018, 0.019, 0.019, 0.018, 0.013, 0.007, 0.004, -0.014, -0.017, -0.033],
  [0.038, 0.042, 0.042, 0.042, 0.043, 0.039, 0.030, 0.017, 0.004, -0.035, -0.047, -0.057],
  [0.056, 0.057, 0.059, 0.058, 0.058, 0.053, 0.032, 0.012, 0.002, -0.046, -0.071, -0.073],
  [0.064, 0.077, 0.076, 0.074, 0.073, 0.057, 0.029, 0.007, 0.012, -0.034, -0.065, -0.041],
  [0.074, 0.086, 0.093, 0.089, 0.080, 0.062, 0.049, 0.022, 0.028, -0.012, -0.002, -0.013],
  [0.079, 0.090, 0.106, 0.106, 0.096, 0.080, 0.068, 0.030, 0.064, 0.015, 0.011, -0.001]
];

// 原始 S&L DlDa / DnDa（副翼符号将在 flattenTransposed(..., -1) 中映射至 AeroVec signConventions）
const DLDA_SL_BY_BETA = [
  [-0.041, -0.052, -0.053, -0.056, -0.050, -0.056, -0.082, -0.059, -0.042, -0.038, -0.027, -0.017],
  [-0.041, -0.053, -0.053, -0.053, -0.050, -0.051, -0.066, -0.043, -0.038, -0.027, -0.023, -0.016],
  [-0.042, -0.053, -0.052, -0.051, -0.049, -0.049, -0.043, -0.035, -0.026, -0.016, -0.018, -0.014],
  [-0.040, -0.052, -0.051, -0.052, -0.048, -0.048, -0.042, -0.037, -0.031, -0.026, -0.017, -0.012],
  [-0.043, -0.049, -0.048, -0.049, -0.043, -0.042, -0.042, -0.036, -0.025, -0.021, -0.016, -0.011],
  [-0.044, -0.048, -0.048, -0.047, -0.042, -0.041, -0.020, -0.028, -0.013, -0.014, -0.011, -0.010],
  [-0.043, -0.049, -0.047, -0.045, -0.042, -0.037, -0.003, -0.013, -0.010, -0.003, -0.007, -0.008]
];

const DLDR_BY_BETA = [
  [0.005, 0.017, 0.014, 0.010, -0.005, 0.009, 0.019, 0.005, 0.0, -0.005, -0.011, 0.008],
  [0.007, 0.016, 0.014, 0.014, 0.013, 0.009, 0.012, 0.005, 0.0, 0.004, 0.009, 0.007],
  [0.013, 0.013, 0.011, 0.012, 0.011, 0.009, 0.008, 0.005, -0.002, 0.005, 0.003, 0.005],
  [0.018, 0.015, 0.015, 0.014, 0.014, 0.014, 0.014, 0.015, 0.013, 0.011, 0.006, 0.001],
  [0.015, 0.014, 0.013, 0.013, 0.012, 0.011, 0.011, 0.010, 0.008, 0.008, 0.007, 0.003],
  [0.021, 0.011, 0.010, 0.011, 0.010, 0.009, 0.008, 0.010, 0.006, 0.005, 0.0, 0.001],
  [0.023, 0.010, 0.011, 0.011, 0.011, 0.010, 0.008, 0.010, 0.006, 0.014, 0.020, 0.0]
];

const DNDA_SL_BY_BETA = [
  [0.001, -0.027, -0.017, -0.013, -0.012, -0.016, 0.001, 0.017, 0.011, 0.017, 0.008, 0.016],
  [0.002, -0.014, -0.016, -0.016, -0.014, -0.019, -0.021, 0.002, 0.012, 0.015, 0.015, 0.011],
  [-0.006, -0.008, -0.006, -0.006, -0.005, -0.008, -0.005, 0.007, 0.004, 0.007, 0.006, 0.006],
  [-0.011, -0.011, -0.010, -0.009, -0.008, -0.006, 0.0, 0.004, 0.007, 0.010, 0.004, 0.010],
  [-0.015, -0.015, -0.014, -0.012, -0.011, -0.008, -0.002, 0.002, 0.006, 0.012, 0.011, 0.011],
  [-0.024, -0.010, -0.004, -0.002, -0.001, 0.003, 0.014, 0.006, -0.001, 0.004, 0.004, 0.006],
  [-0.022, 0.002, -0.003, -0.005, -0.003, -0.001, -0.009, -0.009, -0.001, 0.003, -0.002, 0.001]
];

const DNDR_BY_BETA = [
  [-0.018, -0.052, -0.052, -0.052, -0.054, -0.049, -0.059, -0.051, -0.030, -0.037, -0.026, -0.013],
  [-0.028, -0.051, -0.043, -0.046, -0.045, -0.049, -0.057, -0.052, -0.030, -0.033, -0.030, -0.008],
  [-0.037, -0.041, -0.038, -0.040, -0.040, -0.038, -0.037, -0.030, -0.027, -0.024, -0.019, -0.013],
  [-0.048, -0.045, -0.045, -0.045, -0.044, -0.045, -0.047, -0.048, -0.049, -0.045, -0.033, -0.016],
  [-0.043, -0.044, -0.041, -0.041, -0.040, -0.038, -0.034, -0.035, -0.035, -0.029, -0.022, -0.009],
  [-0.052, -0.034, -0.036, -0.036, -0.035, -0.028, -0.024, -0.023, -0.020, -0.016, -0.010, -0.014],
  [-0.062, -0.034, -0.027, -0.028, -0.027, -0.027, -0.023, -0.023, -0.019, -0.009, -0.025, -0.010]
];

// 旋转阻尼导数表（Cmadot 在 NASA TP-1538 / S&L 简化表中已并入 Cmq）
const DAMP_CXQ = new Float64Array([-0.267, -0.110, 0.308, 1.34, 2.08, 2.91, 2.76, 2.05, 1.50, 1.49, 1.83, 1.21]);
const DAMP_CYR = new Float64Array([0.882, 0.852, 0.876, 0.958, 0.962, 0.974, 0.819, 0.483, 0.590, 1.21, -0.493, -1.04]);
const DAMP_CYP = new Float64Array([-0.108, -0.108, -0.188, 0.110, 0.258, 0.226, 0.344, 0.362, 0.611, 0.529, 0.298, -2.27]);
const DAMP_CZQ = new Float64Array([-8.80, -25.8, -28.9, -31.4, -31.2, -30.7, -27.7, -28.2, -29.0, -29.8, -38.3, -35.3]);
const DAMP_CLR = new Float64Array([-0.126, -0.026, 0.063, 0.113, 0.208, 0.230, 0.319, 0.437, 0.680, 0.100, 0.447, -0.330]);
const DAMP_CLP = new Float64Array([-0.360, -0.359, -0.443, -0.420, -0.383, -0.375, -0.329, -0.294, -0.230, -0.210, -0.120, -0.100]);
const DAMP_CMQ = new Float64Array([-7.21, -0.540, -5.23, -5.26, -6.11, -6.64, -5.69, -6.00, -6.20, -6.40, -6.60, -6.00]);
const DAMP_CNR = new Float64Array([-0.380, -0.363, -0.378, -0.386, -0.370, -0.453, -0.550, -0.582, -0.595, -0.637, -1.02, -0.840]);
const DAMP_CNP = new Float64Array([0.061, 0.052, 0.052, -0.012, -0.013, -0.024, 0.050, 0.150, 0.130, 0.158, 0.240, 0.150]);

/**
 * 构造接入 AeroEngine 的 Stevens & Lewis F-16 CoupledTableModel（全 SI、全 AeroVec signConventions）。
 */
export function createStevensLewisF16TableModel(): CoupledTableModel {
  const unitAxis = new Float64Array([0]);

  const cxTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'deltaE', grid: ELEV_GRID_RAD }
    ],
    values: flattenTransposed(CX_BY_ELEV)
  };

  // Cy = -0.02 * beta_deg - 0.021 * (deltaA_aerovec_deg / 20) + 0.086 * (deltaR_deg / 30)
  const cyBetaTable: NdAeroTable = {
    axes: [{ variable: 'alpha', grid: unitAxis }],
    values: new Float64Array([-0.02 * RAD_TO_DEG]),
    linearScaleVar: { variable: 'beta', refValue: 1.0 }
  };
  const cyAilTable: NdAeroTable = {
    axes: [{ variable: 'alpha', grid: unitAxis }],
    values: new Float64Array([-0.021]), // 符号映射：deltaA_SL = -deltaA_AeroVec
    linearScaleVar: { variable: 'deltaA', refValue: 20.0 * DEG_TO_RAD }
  };
  const cyRdrTable: NdAeroTable = {
    axes: [{ variable: 'alpha', grid: unitAxis }],
    values: new Float64Array([0.086]),
    linearScaleVar: { variable: 'deltaR', refValue: 30.0 * DEG_TO_RAD }
  };

  const czBaseTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: CZ_BETA_GRID_RAD, mirrorAbs: true }
    ],
    values: CZ_ALPHA_BETA_VALUES
  };
  const czElevTable: NdAeroTable = {
    axes: [{ variable: 'alpha', grid: unitAxis }],
    values: new Float64Array([-0.19]),
    linearScaleVar: { variable: 'deltaE', refValue: 25.0 * DEG_TO_RAD }
  };

  const clBaseTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: BETA_POS_GRID_RAD, mirrorAbs: true, oddSymmetry: true }
    ],
    values: flattenTransposed(CL_BY_BETA_POS)
  };
  const clAilTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: BETA_FULL_GRID_RAD }
    ],
    values: flattenTransposed(DLDA_SL_BY_BETA, -1), // AeroVec: 正 deltaA -> 正 Cl
    linearScaleVar: { variable: 'deltaA', refValue: 20.0 * DEG_TO_RAD }
  };
  const clRdrTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: BETA_FULL_GRID_RAD }
    ],
    values: flattenTransposed(DLDR_BY_BETA),
    linearScaleVar: { variable: 'deltaR', refValue: 30.0 * DEG_TO_RAD }
  };

  const cmTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'deltaE', grid: ELEV_GRID_RAD }
    ],
    values: flattenTransposed(CM_BY_ELEV)
  };

  const cnBaseTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: BETA_POS_GRID_RAD, mirrorAbs: true, oddSymmetry: true }
    ],
    values: flattenTransposed(CN_BY_BETA_POS)
  };
  const cnAilTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: BETA_FULL_GRID_RAD }
    ],
    values: flattenTransposed(DNDA_SL_BY_BETA, -1), // AeroVec: deltaA_SL = -deltaA_AeroVec
    linearScaleVar: { variable: 'deltaA', refValue: 20.0 * DEG_TO_RAD }
  };
  const cnRdrTable: NdAeroTable = {
    axes: [
      { variable: 'alpha', grid: ALPHA_GRID_RAD },
      { variable: 'beta', grid: BETA_FULL_GRID_RAD }
    ],
    values: flattenTransposed(DNDR_BY_BETA),
    linearScaleVar: { variable: 'deltaR', refValue: 30.0 * DEG_TO_RAD }
  };

  return new CoupledTableModel({
    fidelity: 'wind_tunnel',
    axes: 'body',
    geometry: SL_F16_GEOMETRY,
    c1Tables: [cxTable],
    c2Tables: [cyBetaTable, cyAilTable, cyRdrTable],
    c3Tables: [czBaseTable, czElevTable],
    clTables: [clBaseTable, clAilTable, clRdrTable],
    cmTables: [cmTable],
    cnTables: [cnBaseTable, cnAilTable, cnRdrTable],
    damping: {
      alphaGridRad: ALPHA_GRID_RAD,
      cxq: DAMP_CXQ,
      cyr: DAMP_CYR,
      cyp: DAMP_CYP,
      czq: DAMP_CZQ,
      clr: DAMP_CLR,
      clp: DAMP_CLP,
      cmq: DAMP_CMQ,
      cmAlphaDotMergedInCmq: true,
      cnr: DAMP_CNR,
      cnp: DAMP_CNP,
      vMinMS: 5.0
    }
  });
}

// Stevens & Lewis F100 简化推力表（海拔 m × 马赫数，推力精确转换为 N）
export const SL_THRUST_ALT_M = Float64Array.from(
  [0, 10000, 20000, 30000, 40000, 50000],
  (ft) => ft * FT_TO_M
);
export const SL_THRUST_MACH = new Float64Array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);

export const SL_THRUST_IDLE_N = flattenTransposed(
  [
    [1060, 670, 890, 1140, 1500, 1860],
    [635, 425, 690, 1010, 1330, 1700],
    [60, 25, 345, 755, 1130, 1525],
    [-1020, -710, -300, 350, 910, 1360],
    [-2700, -1900, -1300, -247, 600, 1100],
    [-3600, -1400, -595, -342, -200, 700]
  ],
  LBF_TO_N
);

export const SL_THRUST_MIL_N = flattenTransposed(
  [
    [12680, 9150, 6200, 3950, 2450, 1400],
    [12680, 9150, 6313, 4040, 2470, 1400],
    [12610, 9312, 6610, 4290, 2600, 1560],
    [12640, 9839, 7090, 4660, 2840, 1660],
    [12390, 10176, 7750, 5320, 3250, 1930],
    [11680, 9848, 8050, 6100, 3800, 2310]
  ],
  LBF_TO_N
);

export const SL_THRUST_MAX_N = flattenTransposed(
  [
    [20000, 15000, 10800, 7000, 4000, 2500],
    [21420, 15700, 11225, 7323, 4435, 2600],
    [22700, 16860, 12250, 8154, 5000, 2835],
    [24240, 18910, 13760, 9285, 5700, 3215],
    [26070, 21075, 15975, 11115, 6860, 3950],
    [28886, 23319, 18300, 13484, 8642, 5057]
  ],
  LBF_TO_N
);
