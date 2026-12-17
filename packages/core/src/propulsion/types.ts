/**
 * 推进系统、矢量喷口与燃气舵公共类型定义（全链路 SI + FRD 机体系，热路径零堆分配）。
 */

import type { SixDofLoads } from '../dynamics/SixDofBody.js';
import { createVec3, vec3Add, vec3Zero } from '../math/vec3.js';

export type PropulsionFidelity =
  | 'wind_tunnel'
  | 'parametric_open'
  | 'synthetic_extension'
  | 'illustrative';

export interface ThrustLineAngles {
  /** 推力线俯仰安装角 (rad)，绕 FRD +Y 轴右手旋转，正值使推力指向前上方 (-Z) */
  readonly pitchRad: number;
  /** 推力线偏航安装角 (rad)，绕 FRD +Z 轴右手旋转，正值使推力指向前右方 (+Y) */
  readonly yawRad: number;
}

/**
 * 单个推进单元的完整载荷输出工作区（构造时预分配，热路径原地写入）。
 */
export interface PropulsionOutput {
  /** 推进推力与燃气舵合力 F_prop = F_vec + F_vane（不含冲压阻力，FRD，N） */
  readonly propForceBodyN: Float64Array;
  /** 推进推力与燃气舵绕瞬时质心力矩（FRD，N*m） */
  readonly propMomentCgNm: Float64Array;
  /** 进气口冲压阻力 F_ram = -mdot_air * v_air（FRD，N） */
  readonly ramForceBodyN: Float64Array;
  /** 进气口冲压阻力绕瞬时质心力矩 M_ram = (r_inlet - r_cg) × F_ram（FRD，N*m） */
  readonly ramMomentCgNm: Float64Array;
  /** 旋转转子角动量 H_rotor（FRD，N*m*s） */
  readonly rotorAngularMomentumNms: Float64Array;
  /** 转子加速反扭矩源项 I_rotor * Omega_dot（FRD，N*m，动力学方程中按负号进入） */
  readonly rotorAccelTorqueNm: Float64Array;
  /** 火箭喷口排气面坐标 r_e（结构基准 FRD，m），仅火箭燃烧时有效 */
  readonly jetExitPointM: Float64Array;
  /** 火箭推进剂质量流出率 mdot_p >= 0（kg/s），用于 Thomson 射流阻尼 */
  jetMassFlowRateKgS: number;
  /** 总燃油或装药质量消耗率 >= 0（kg/s） */
  fuelFlowKgS: number;
  /** 净推力沿机体 +X 分量（仅遥测参考，N） */
  netThrustBodyXN: number;
  /** 发动机毛推力（偏转及燃气舵损耗前，N） */
  grossThrustN: number;
  /** 实际进气质量流量（涡扇，kg/s） */
  airMassFlowKgS: number;
}

export function createPropulsionOutput(): PropulsionOutput {
  return {
    propForceBodyN: createVec3(),
    propMomentCgNm: createVec3(),
    ramForceBodyN: createVec3(),
    ramMomentCgNm: createVec3(),
    rotorAngularMomentumNms: createVec3(),
    rotorAccelTorqueNm: createVec3(),
    jetExitPointM: createVec3(),
    jetMassFlowRateKgS: 0,
    fuelFlowKgS: 0,
    netThrustBodyXN: 0,
    grossThrustN: 0,
    airMassFlowKgS: 0
  };
}

export function clearPropulsionOutput(out: PropulsionOutput): void {
  vec3Zero(out.propForceBodyN);
  vec3Zero(out.propMomentCgNm);
  vec3Zero(out.ramForceBodyN);
  vec3Zero(out.ramMomentCgNm);
  vec3Zero(out.rotorAngularMomentumNms);
  vec3Zero(out.rotorAccelTorqueNm);
  vec3Zero(out.jetExitPointM);
  out.jetMassFlowRateKgS = 0;
  out.fuelFlowKgS = 0;
  out.netThrustBodyXN = 0;
  out.grossThrustN = 0;
  out.airMassFlowKgS = 0;
}

/**
 * 将单个推进输出累加到 SixDofLoads（可选绑定对应的可变质量槽索引）。
 */
export function accumulatePropulsionToSixDofLoads(
  prop: PropulsionOutput,
  loads: SixDofLoads,
  variableMassIndex = -1
): void {
  vec3Add(loads.forceBodyN, loads.forceBodyN, prop.propForceBodyN);
  vec3Add(loads.forceBodyN, loads.forceBodyN, prop.ramForceBodyN);
  vec3Add(loads.momentCgNm, loads.momentCgNm, prop.propMomentCgNm);
  vec3Add(loads.momentCgNm, loads.momentCgNm, prop.ramMomentCgNm);
  vec3Add(loads.rotorAngularMomentumNms, loads.rotorAngularMomentumNms, prop.rotorAngularMomentumNms);
  vec3Add(loads.rotorAccelTorqueNm, loads.rotorAccelTorqueNm, prop.rotorAccelTorqueNm);

  if (prop.jetMassFlowRateKgS > 0) {
    // 若多台火箭同时工作，按质量流量加权合成等效排气点（单台时精确等于其 r_e）
    const prevFlow = loads.jetMassFlowRateKgS;
    const totalFlow = prevFlow + prop.jetMassFlowRateKgS;
    if (prevFlow <= 0) {
      loads.jetExitPointM[0] = prop.jetExitPointM[0]!;
      loads.jetExitPointM[1] = prop.jetExitPointM[1]!;
      loads.jetExitPointM[2] = prop.jetExitPointM[2]!;
    } else {
      const inv = 1 / totalFlow;
      loads.jetExitPointM[0] =
        (loads.jetExitPointM[0]! * prevFlow + prop.jetExitPointM[0]! * prop.jetMassFlowRateKgS) * inv;
      loads.jetExitPointM[1] =
        (loads.jetExitPointM[1]! * prevFlow + prop.jetExitPointM[1]! * prop.jetMassFlowRateKgS) * inv;
      loads.jetExitPointM[2] =
        (loads.jetExitPointM[2]! * prevFlow + prop.jetExitPointM[2]! * prop.jetMassFlowRateKgS) * inv;
    }
    loads.jetMassFlowRateKgS = totalFlow;
  }

  if (variableMassIndex >= 0 && variableMassIndex < loads.commandedBurnRatesKgS.length) {
    loads.commandedBurnRatesKgS[variableMassIndex] =
      loads.commandedBurnRatesKgS[variableMassIndex]! + prop.fuelFlowKgS;
  }
}

/**
 * 归一化三维向量并消除负零，返回模长。
 */
export function normalizeAxis(out: Float64Array, x: number, y: number, z: number): number {
  const n = Math.hypot(x, y, z);
  if (n <= 1e-15) {
    throw new Error(`Invalid zero-length axis vector: [${x}, ${y}, ${z}]`);
  }
  const inv = 1 / n;
  const nx = x * inv;
  const ny = y * inv;
  const nz = z * inv;
  out[0] = nx === 0 ? 0 : nx;
  out[1] = ny === 0 ? 0 : ny;
  out[2] = nz === 0 ? 0 : nz;
  return n;
}

/**
 * 消除 IEEE-754 负零（-0 -> +0），保证严格清零断言稳定。
 */
export function cleanZero(v: number): number {
  return v === 0 ? 0 : v;
}

/**
 * 由零偏安装角 (pitchRad, yawRad) 计算 FRD 单位推力矢量 u_thrust = R_z(yaw) * R_y(pitch) * [1, 0, 0]^T。
 */
export function computeNominalThrustDirection(
  out: Float64Array,
  angles?: ThrustLineAngles
): void {
  const pitch = angles?.pitchRad ?? 0;
  const yaw = angles?.yawRad ?? 0;
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  out[0] = cleanZero(cp * cy);
  out[1] = cleanZero(cp * sy);
  out[2] = cleanZero(-sp);
}

/**
 * Rodrigues 右手定则轴角旋转：绕单位轴 axis 旋转 angleRad，将向量 vec 原地写入 out（允许 out === vec）。
 */
export function rotateVecAroundUnitAxis(
  out: Float64Array,
  vec: Float64Array,
  axis: Float64Array,
  angleRad: number
): void {
  if (angleRad === 0) {
    out[0] = cleanZero(vec[0]!);
    out[1] = cleanZero(vec[1]!);
    out[2] = cleanZero(vec[2]!);
    return;
  }
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  const oneMinusC = 1 - c;

  const vx = vec[0]!;
  const vy = vec[1]!;
  const vz = vec[2]!;
  const ax = axis[0]!;
  const ay = axis[1]!;
  const az = axis[2]!;

  const dot = ax * vx + ay * vy + az * vz;
  const cx = ay * vz - az * vy;
  const cy = az * vx - ax * vz;
  const cz = ax * vy - ay * vx;

  out[0] = cleanZero(vx * c + cx * s + ax * dot * oneMinusC);
  out[1] = cleanZero(vy * c + cy * s + ay * dot * oneMinusC);
  out[2] = cleanZero(vz * c + cz * s + az * dot * oneMinusC);
}
