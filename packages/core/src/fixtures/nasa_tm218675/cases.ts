/**
 * NASA/TM-2015-218675 (NESC Check-Cases for Verification of 6-Degree-of-Freedom Flight Vehicle Simulations)
 * 独立外部基准夹具配置。
 *
 * 兼容性说明（物理诚实性记录）：
 * - 原始 NASA/TM-2015-218675 Vol. II 大气算例（Atmos_01 Dropped Sphere、Atmos_02 Tumbling Brick）
 *   采用 WGS-84 旋转椭球地球与 J2 重力场；
 * - 本物理内核固定采用平地球非旋转假设（NED + 可配置重力模式），严禁改动积分器去凑椭球基准；
 * - 本夹具严格保留原报告中 U.S. Standard Face Brick 与球体的精确质量/惯量参数（精确英制转 SI）：
 *   1. Atmos_01 兼容算例：平地球无阻力抛体（支持 constant 与 inverse_square 两种可配置重力模式校验解析真值）；
 *   2. Atmos_02 无阻尼翻滚砖：无气动力且重力过质心，其欧拉转动动力学与地球形状/自转严格解耦，
 *      与原始报告的纯转动动力学完全同构；
 *   3. Atmos_02 Dzhanibekov 中间轴翻转：基于同一标准砖主轴惯量（Ixx < Iyy < Izz）绕中间轴 Y 旋转并施加微扰。
 */

import type { GravityMode } from '../../atmosphere/ISA1976.js';
import type { MassModelConfig } from '../../mass/MassProperties.js';

export const SLUG_TO_KG = 14.593902937206364;
export const FT_TO_M = 0.3048;
export const SLUG_FT2_TO_KG_M2 = SLUG_TO_KG * FT_TO_M * FT_TO_M;
export const DEG_TO_RAD = Math.PI / 180;

export interface NasaCheckCaseProvenance {
  readonly document: string;
  readonly caseId: string;
  readonly earthModelCompatibility: string;
  readonly gravityMode: GravityMode;
}

/**
 * NASA/TM-2015-218675 Vol. II Appendix: U.S. Standard Face Brick
 * 尺寸：8 in × 4 in × 2.25 in
 * 原始英制参数：
 *   m   = 0.155404754 slug (5.0 lbm)
 *   Ixx = 0.001894220 slug*ft^2
 *   Iyy = 0.006211019 slug*ft^2 (中间主轴：Ixx < Iyy < Izz)
 *   Izz = 0.007194665 slug*ft^2
 */
export const NASA_BRICK_MASS_CONFIG: MassModelConfig = {
  airframe: {
    id: 'us_standard_face_brick',
    massKg: 0.155404754 * SLUG_TO_KG,
    positionM: [0, 0, 0],
    inertia: {
      ixx: 0.001894220 * SLUG_FT2_TO_KG_M2,
      iyy: 0.006211019 * SLUG_FT2_TO_KG_M2,
      izz: 0.007194665 * SLUG_FT2_TO_KG_M2,
      ixy: 0,
      ixz: 0,
      iyz: 0
    }
  },
  variableMasses: []
};

/**
 * NASA/TM-2015-218675 Atmos_01 球体质量属性（1.0 slug 球体，r = 0.5 ft，无阻力）。
 */
export const NASA_SPHERE_MASS_CONFIG: MassModelConfig = {
  airframe: {
    id: 'nesc_dragless_sphere',
    massKg: 1.0 * SLUG_TO_KG,
    positionM: [0, 0, 0],
    inertia: {
      ixx: 0.1 * SLUG_FT2_TO_KG_M2,
      iyy: 0.1 * SLUG_FT2_TO_KG_M2,
      izz: 0.1 * SLUG_FT2_TO_KG_M2
    }
  },
  variableMasses: []
};

export const ATMOS_01_FLAT_EARTH_PROVENANCE: NasaCheckCaseProvenance = {
  document: 'NASA/TM-2015-218675 Vol. II (NESC 6-DOF Check-Cases)',
  caseId: 'Atmos_01 (Flat-Earth Non-Rotating Adaptation)',
  earthModelCompatibility:
    '原报告使用 WGS-84 旋转椭球；本夹具在平地球非旋转下通过可配置重力模式（constant / inverse_square）校核无阻力抛体解析真值与机械能守恒',
  gravityMode: 'constant'
};

export const ATMOS_02_TUMBLING_BRICK_PROVENANCE: NasaCheckCaseProvenance = {
  document: 'NASA/TM-2015-218675 Vol. II (NESC 6-DOF Check-Cases)',
  caseId: 'Atmos_02 (Tumbling U.S. Standard Face Brick, No Damping)',
  earthModelCompatibility:
    '无气动力且重力过质心，纯欧拉转动动力学与地球形状及自转完全解耦，平地球与 WGS-84 下机体系角速率演化完全同构',
  gravityMode: 'inverse_square'
};

export const ATMOS_02_INITIAL_RATES_RAD_S = [
  10 * DEG_TO_RAD,
  20 * DEG_TO_RAD,
  30 * DEG_TO_RAD
] as const;

export const DZHANIBEKOV_INITIAL_RATES_RAD_S = [0.05, 10.0, 0.0] as const;
