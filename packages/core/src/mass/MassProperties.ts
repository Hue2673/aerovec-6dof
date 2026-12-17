/**
 * 动态质量、质心与完整 3x3 惯性张量合成模块（含完整 I_xz 与所有惯性积）。
 *
 * 惯性张量符号约定（航空航天标准，满足 H = I * omega）：
 *       [  Ixx   -Ixy   -Ixz ]
 *   I = [ -Ixy    Iyy   -Iyz ]
 *       [ -Ixz   -Iyz    Izz ]
 * 其中：
 *   Ixx = ∫(y^2 + z^2) dm,  Iyy = ∫(x^2 + z^2) dm,  Izz = ∫(x^2 + y^2) dm
 *   Ixy = ∫(x y) dm,        Ixz = ∫(x z) dm,        Iyz = ∫(y z) dm
 *
 * 平行轴定理（矩阵形式，零符号歧义）：
 *   对于质心偏移 Δr = r_k - r_cg 的部件 k：
 *   I_total = Σ_k ( I_k_self + m_k * ( ||Δr||^2 * E_3 - Δr * Δr^T ) )
 *
 * 变质量安全机制：
 * - 油箱/装药接近空箱（m_i < emptyCutoffEpsilon）时，消耗率经 C^1 三次 Hermite 平滑截止，
 *   保证 RK4 任意子阶段内均不出现 m_i < 0。
 */

import { createMat3, mat3Invert, mat3Zero } from '../math/mat3.js';
import { smoothstep01 } from '../math/interp.js';
import { createVec3 } from '../math/vec3.js';

export interface InertiaComponents {
  /** Ixx (kg*m^2) */
  ixx: number;
  /** Iyy (kg*m^2) */
  iyy: number;
  /** Izz (kg*m^2) */
  izz: number;
  /** Ixy = ∫ x y dm (kg*m^2)，张量非对角元为 -Ixy */
  ixy?: number;
  /** Ixz = ∫ x z dm (kg*m^2)，张量非对角元为 -Ixz */
  ixz?: number;
  /** Iyz = ∫ y z dm (kg*m^2)，张量非对角元为 -Iyz */
  iyz?: number;
}

export interface RigidMassComponent {
  readonly id: string;
  /** 质量 (kg) */
  readonly massKg: number;
  /** 部件自身质心在结构基准 FRD 系下的坐标 [x, y, z] (m) */
  readonly positionM: readonly [number, number, number];
  /** 部件绕自身质心的惯性张量分量 (kg*m^2) */
  readonly inertia: InertiaComponents;
}

export interface VariableMassComponent {
  readonly id: string;
  /** 满载容量/装药质量 (kg) */
  readonly maxMassKg: number;
  /** 初始质量 (kg) */
  readonly initialMassKg: number;
  /** 满载时质心位置 [x, y, z] (m) */
  readonly fullPositionM: readonly [number, number, number];
  /** 接近空载时质心位置 [x, y, z] (m)（默认与满载一致；固体火箭可随燃耗移动） */
  readonly emptyPositionM?: readonly [number, number, number];
  /** 满载时部件绕自身质心的惯性张量 (kg*m^2) */
  readonly fullInertia: InertiaComponents;
  /** 空箱临界平滑截止阈值 epsilon (kg)，默认 1e-3 */
  readonly emptyCutoffKg?: number;
}

export interface DetachableStoreComponent extends RigidMassComponent {
  /** 初始是否处于挂载状态（分离后设为 false 立即从质量与惯量合成中剔除） */
  attached: boolean;
}

export interface MassModelConfig {
  /** 固定骨架（含结构、航电、干引擎等） */
  readonly airframe: RigidMassComponent;
  /** 可变质量块（油箱或固体装药，按顺序映射到状态向量的可变质量段） */
  readonly variableMasses: readonly VariableMassComponent[];
  /** 可剥离外挂 */
  readonly stores?: readonly DetachableStoreComponent[];
}

export interface MassSnapshot {
  /** 总质量 m (kg) */
  totalMassKg: number;
  /** 瞬时质心在结构基准 FRD 下的坐标 [x_cg, y_cg, z_cg] (m) */
  readonly cgM: Float64Array;
  /** 绕瞬时质心的完整对称 3x3 惯性张量 I (kg*m^2) */
  readonly inertia: Float64Array;
  /** 惯性张量逆矩阵 I^{-1} */
  readonly inertiaInv: Float64Array;
}

export function createMassSnapshot(): MassSnapshot {
  return {
    totalMassKg: 0,
    cgM: createVec3(),
    inertia: createMat3(),
    inertiaInv: createMat3()
  };
}

/**
 * 燃油/装药接近空箱时的 C^1 平滑质量流率截止函数（确保 RK4 任意 stage 内 m_i >= 0）。
 *
 * @param currentMassKg 当前子阶段剩余质量 m_i (kg)
 * @param commandedBurnRateKgS 指令消耗率 >= 0 (kg/s)
 * @param emptyCutoffKg 平滑截止带宽 epsilon (kg)
 * @returns 实际有效消耗率 >= 0 (kg/s)
 */
export function smoothMassFlowCutoff(
  currentMassKg: number,
  commandedBurnRateKgS: number,
  emptyCutoffKg = 1e-3
): number {
  if (commandedBurnRateKgS <= 0 || currentMassKg <= 0) return 0;
  if (emptyCutoffKg <= 0 || currentMassKg >= emptyCutoffKg) return commandedBurnRateKgS;
  return commandedBurnRateKgS * smoothstep01(currentMassKg / emptyCutoffKg);
}

/**
 * 将单个部件绕其自身质心的惯量 + 平行轴移轴项原地累加至 3x3 惯性张量矩阵。
 */
function accumulateComponentInertia(
  outI: Float64Array,
  mass: number,
  selfIxx: number,
  selfIyy: number,
  selfIzz: number,
  selfIxy: number,
  selfIxz: number,
  selfIyz: number,
  dx: number,
  dy: number,
  dz: number
): void {
  const dx2 = dx * dx;
  const dy2 = dy * dy;
  const dz2 = dz * dz;

  const ixx = selfIxx + mass * (dy2 + dz2);
  const iyy = selfIyy + mass * (dx2 + dz2);
  const izz = selfIzz + mass * (dx2 + dy2);

  // 非对角元 I_tensor[r,c] = -I_rc，其中 I_rc_total = I_rc_self + m * d_r * d_c
  const negIxy = -(selfIxy + mass * dx * dy);
  const negIxz = -(selfIxz + mass * dx * dz);
  const negIyz = -(selfIyz + mass * dy * dz);

  outI[0] = outI[0]! + ixx;
  outI[1] = outI[1]! + negIxy;
  outI[2] = outI[2]! + negIxz;

  outI[3] = outI[3]! + negIxy;
  outI[4] = outI[4]! + iyy;
  outI[5] = outI[5]! + negIyz;

  outI[6] = outI[6]! + negIxz;
  outI[7] = outI[7]! + negIyz;
  outI[8] = outI[8]! + izz;
}

export class MassPropertiesModel {
  public readonly airframe: RigidMassComponent;
  public readonly variableMasses: readonly VariableMassComponent[];
  public readonly stores: DetachableStoreComponent[];

  // 预分配每部件当前质心缓存，避免热路径分配数组
  private readonly varPosX: Float64Array;
  private readonly varPosY: Float64Array;
  private readonly varPosZ: Float64Array;
  private readonly varMassEff: Float64Array;
  private readonly varFrac: Float64Array;

  constructor(config: MassModelConfig) {
    this.airframe = config.airframe;
    this.variableMasses = config.variableMasses;
    this.stores = (config.stores ?? []).map((s) => ({ ...s }));

    const nVar = this.variableMasses.length;
    this.varPosX = new Float64Array(nVar);
    this.varPosY = new Float64Array(nVar);
    this.varPosZ = new Float64Array(nVar);
    this.varMassEff = new Float64Array(nVar);
    this.varFrac = new Float64Array(nVar);
  }

  public get variableMassCount(): number {
    return this.variableMasses.length;
  }

  /** 将所有可变质量初始值写入状态向量指定偏移 */
  public writeInitialVariableMasses(state: Float64Array, offset: number): void {
    for (let i = 0; i < this.variableMasses.length; i++) {
      state[offset + i] = this.variableMasses[i]!.initialMassKg;
    }
  }

  /** 设置外挂挂载/剥离状态（离散事件边界调用） */
  public setStoreAttached(storeId: string, attached: boolean): boolean {
    for (let i = 0; i < this.stores.length; i++) {
      const st = this.stores[i]!;
      if (st.id === storeId) {
        st.attached = attached;
        return true;
      }
    }
    return false;
  }

  /**
   * 给定当前状态向量中的可变质量段，原地合成总质量、瞬时质心、完整 3x3 惯性张量与逆矩阵（零堆分配）。
   */
  public evaluateInPlace(
    state: Float64Array,
    varMassOffset: number,
    out: MassSnapshot
  ): MassSnapshot {
    const af = this.airframe;
    let totalMass = af.massKg;
    let mx = af.massKg * af.positionM[0];
    let my = af.massKg * af.positionM[1];
    let mz = af.massKg * af.positionM[2];

    const nVar = this.variableMasses.length;
    for (let i = 0; i < nVar; i++) {
      const vm = this.variableMasses[i]!;
      const rawM = state[varMassOffset + i]!;
      const m = rawM > 0 ? rawM : 0;
      const frac = vm.maxMassKg > 0 ? Math.min(1, m / vm.maxMassKg) : 0;
      const emptyPos = vm.emptyPositionM ?? vm.fullPositionM;

      const px = emptyPos[0] + (vm.fullPositionM[0] - emptyPos[0]) * frac;
      const py = emptyPos[1] + (vm.fullPositionM[1] - emptyPos[1]) * frac;
      const pz = emptyPos[2] + (vm.fullPositionM[2] - emptyPos[2]) * frac;

      this.varMassEff[i] = m;
      this.varFrac[i] = frac;
      this.varPosX[i] = px;
      this.varPosY[i] = py;
      this.varPosZ[i] = pz;

      totalMass += m;
      mx += m * px;
      my += m * py;
      mz += m * pz;
    }

    const nStores = this.stores.length;
    for (let i = 0; i < nStores; i++) {
      const st = this.stores[i]!;
      if (!st.attached) continue;
      totalMass += st.massKg;
      mx += st.massKg * st.positionM[0];
      my += st.massKg * st.positionM[1];
      mz += st.massKg * st.positionM[2];
    }

    if (totalMass <= 1e-12) {
      throw new Error(`Total vehicle mass collapsed to non-positive value: ${totalMass}`);
    }

    const invM = 1 / totalMass;
    const cgX = mx * invM;
    const cgY = my * invM;
    const cgZ = mz * invM;

    out.totalMassKg = totalMass;
    out.cgM[0] = cgX;
    out.cgM[1] = cgY;
    out.cgM[2] = cgZ;

    mat3Zero(out.inertia);

    // 1. 骨架
    accumulateComponentInertia(
      out.inertia,
      af.massKg,
      af.inertia.ixx,
      af.inertia.iyy,
      af.inertia.izz,
      af.inertia.ixy ?? 0,
      af.inertia.ixz ?? 0,
      af.inertia.iyz ?? 0,
      af.positionM[0] - cgX,
      af.positionM[1] - cgY,
      af.positionM[2] - cgZ
    );

    // 2. 可变质量块（自身惯量按质量比线性缩放）
    for (let i = 0; i < nVar; i++) {
      const m = this.varMassEff[i]!;
      if (m <= 0) continue;
      const vm = this.variableMasses[i]!;
      const f = this.varFrac[i]!;
      accumulateComponentInertia(
        out.inertia,
        m,
        vm.fullInertia.ixx * f,
        vm.fullInertia.iyy * f,
        vm.fullInertia.izz * f,
        (vm.fullInertia.ixy ?? 0) * f,
        (vm.fullInertia.ixz ?? 0) * f,
        (vm.fullInertia.iyz ?? 0) * f,
        this.varPosX[i]! - cgX,
        this.varPosY[i]! - cgY,
        this.varPosZ[i]! - cgZ
      );
    }

    // 3. 在挂外挂
    for (let i = 0; i < nStores; i++) {
      const st = this.stores[i]!;
      if (!st.attached) continue;
      accumulateComponentInertia(
        out.inertia,
        st.massKg,
        st.inertia.ixx,
        st.inertia.iyy,
        st.inertia.izz,
        st.inertia.ixy ?? 0,
        st.inertia.ixz ?? 0,
        st.inertia.iyz ?? 0,
        st.positionM[0] - cgX,
        st.positionM[1] - cgY,
        st.positionM[2] - cgZ
      );
    }

    mat3Invert(out.inertiaInv, out.inertia);
    return out;
  }
}
