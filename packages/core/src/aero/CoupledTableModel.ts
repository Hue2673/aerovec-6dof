/**
 * 耦合风洞查表气动模型（CoupledTableModel）。
 *
 * 特性：
 * - 支持耦合主表 (α, β, M) 或 (α, β, δ_e, M) 与舵效增量表 ΔC(α, β, δ, M)；
 * - 支持完整旋转阻尼导数表（CXq, CYp, CYr, CZq, Clp, Clr, Cmq, Cmadot, Cnp, Cnr），
 *   低速旋转阻尼严格使用 max(V, vMin) 保护（防止尾滑/悬停奇点发散）；
 * - 支持可选旋转天平表 C(α, Ω b / (2V))；
 * - 显式声明 axes: 'body' | 'stability' | 'wind'，并在输出前自动统一转换至 FRD 体轴；
 * - 热路径复用预分配 HuntCursor，零堆分配，严格禁止表外外推。
 */

import { stabilityToBody, windToBody } from '../math/frames.js';
import {
  createHuntCursor,
  interp1D,
  interp2D,
  interp3D,
  interp4D,
  type HuntCursor
} from '../math/interp.js';
import { createVec3 } from '../math/vec3.js';
import {
  type AeroAxes,
  type AeroEvalInput,
  type AeroSubModel,
  type BodyAeroCoeffs,
  type FidelityTag,
  type ReferenceGeometry
} from './types.js';

export type AxisVarName = 'alpha' | 'beta' | 'mach' | 'deltaE' | 'deltaA' | 'deltaR' | 'omegaHat';

export interface TableAxisSpec {
  readonly variable: AxisVarName;
  /** 严格递增断点数组（角度统一为 rad） */
  readonly grid: Float64Array;
  /** 若为 true，则对输入取绝对值查表（如对称侧滑表 Cl(α, |β|)） */
  readonly mirrorAbs?: boolean;
  /** 若为 true 且 mirrorAbs 为 true，则结果乘以 sign(var)（反对称系数如 Cl, Cn） */
  readonly oddSymmetry?: boolean;
}

export interface NdAeroTable {
  readonly axes: readonly TableAxisSpec[];
  /** 行主序扁平值数组 */
  readonly values: Float64Array;
  /** 若配置，表示该表仅作用于线性控制面乘数（如 ΔCl(α,β) * (δa / δa_ref)） */
  readonly linearScaleVar?: {
    readonly variable: 'deltaE' | 'deltaA' | 'deltaR' | 'beta';
    readonly refValue: number;
  };
}

export interface RotaryDampingTables {
  readonly alphaGridRad: Float64Array;
  readonly cxq?: Float64Array;
  readonly cyp?: Float64Array;
  readonly cyr?: Float64Array;
  readonly czq?: Float64Array;
  readonly clp?: Float64Array;
  readonly clr?: Float64Array;
  readonly cmq?: Float64Array;
  /** 若已并入 Cmq（如 NASA TP-1538），则置 cmAlphaDotMergedInCmq = true 并将 cmadot 留空 */
  readonly cmadot?: Float64Array;
  readonly cmAlphaDotMergedInCmq?: boolean;
  readonly cnp?: Float64Array;
  readonly cnr?: Float64Array;
  /** 低速旋转阻尼分母保护下限 V_min (m/s) */
  readonly vMinMS: number;
}

export interface CoupledTableModelConfig {
  readonly fidelity: FidelityTag;
  /** 数据表原始轴系：'body' (CX,CY,CZ) | 'stability' (-CD,CY,-CL) | 'wind' (-CD,CY,-CL) */
  readonly axes: AeroAxes;
  readonly geometry: ReferenceGeometry;
  /**
   * 6 个通道的表格列表（每通道可含 1 张主表 + 多张舵效增量表，内部按约定求和）。
   * 若 axes 为 'stability' 或 'wind'，前三个通道分别对应 [C_D, C_Y, C_L]（正阻力/正侧力/正升力），
   * 模型将自动按 F_s = [-C_D, C_Y, -C_L] 转换到 FRD 体轴 [C_X, C_Y, C_Z]。
   */
  readonly c1Tables: readonly NdAeroTable[]; // body: CX, stability/wind: CD
  readonly c2Tables: readonly NdAeroTable[]; // CY
  readonly c3Tables: readonly NdAeroTable[]; // body: CZ, stability/wind: CL
  readonly clTables: readonly NdAeroTable[];
  readonly cmTables: readonly NdAeroTable[];
  readonly cnTables: readonly NdAeroTable[];
  /** 旋转阻尼表 */
  readonly damping?: RotaryDampingTables;
  /** 可选旋转天平增量表（按 alpha 与 omegaHat = Ω b / (2 max(V, vMin)) 查表） */
  readonly rotaryBalance?: {
    readonly clTable?: NdAeroTable;
    readonly cmTable?: NdAeroTable;
    readonly cnTable?: NdAeroTable;
  };
}

function getVarValue(
  variable: AxisVarName,
  input: AeroEvalInput,
  omegaHat: number
): number {
  switch (variable) {
    case 'alpha':
      return input.alphaRad;
    case 'beta':
      return input.betaRad;
    case 'mach':
      return input.mach;
    case 'deltaE':
      return input.deltaERad;
    case 'deltaA':
      return input.deltaARad;
    case 'deltaR':
      return input.deltaRRad;
    case 'omegaHat':
      return omegaHat;
  }
}

function evalNdTable(
  table: NdAeroTable,
  input: AeroEvalInput,
  omegaHat: number,
  cursor: HuntCursor
): number {
  const axes = table.axes;
  const nd = axes.length;
  let signFactor = 1;

  const coord = (idx: number): number => {
    const ax = axes[idx]!;
    const raw = getVarValue(ax.variable, input, omegaHat);
    if (ax.mirrorAbs) {
      if (ax.oddSymmetry) {
        if (raw < 0) signFactor = -signFactor;
        else if (raw === 0) signFactor = 0;
      }
      return Math.abs(raw);
    }
    return raw;
  };

  let val = 0;
  if (nd === 1) {
    val = interp1D(axes[0]!.grid, table.values, coord(0), cursor, 0);
  } else if (nd === 2) {
    val = interp2D(axes[0]!.grid, axes[1]!.grid, table.values, coord(0), coord(1), cursor, 0);
  } else if (nd === 3) {
    val = interp3D(
      axes[0]!.grid,
      axes[1]!.grid,
      axes[2]!.grid,
      table.values,
      coord(0),
      coord(1),
      coord(2),
      cursor,
      0
    );
  } else if (nd === 4) {
    val = interp4D(
      axes[0]!.grid,
      axes[1]!.grid,
      axes[2]!.grid,
      axes[3]!.grid,
      table.values,
      coord(0),
      coord(1),
      coord(2),
      coord(3),
      cursor,
      0
    );
  } else {
    throw new Error(`Unsupported NdAeroTable dimension: ${nd}`);
  }

  val *= signFactor;

  if (table.linearScaleVar) {
    const scaleRaw = getVarValue(table.linearScaleVar.variable, input, omegaHat);
    val *= scaleRaw / table.linearScaleVar.refValue;
  }
  return val;
}

export class CoupledTableModel implements AeroSubModel {
  public readonly fidelity: FidelityTag;
  public readonly axes: AeroAxes;
  public readonly geometry: ReferenceGeometry;
  private readonly cfg: CoupledTableModelConfig;

  // 为每张表预分配 HuntCursor，热路径零堆分配
  private readonly c1Cursors: HuntCursor[];
  private readonly c2Cursors: HuntCursor[];
  private readonly c3Cursors: HuntCursor[];
  private readonly clCursors: HuntCursor[];
  private readonly cmCursors: HuntCursor[];
  private readonly cnCursors: HuntCursor[];
  private readonly dampCursor: HuntCursor;
  private readonly rbCursors: [HuntCursor, HuntCursor, HuntCursor];
  private readonly forceTmp = createVec3();
  private readonly forceBodyTmp = createVec3();

  constructor(config: CoupledTableModelConfig) {
    this.fidelity = config.fidelity;
    this.axes = config.axes;
    this.geometry = config.geometry;
    this.cfg = config;

    const alloc = (tables: readonly NdAeroTable[]) =>
      tables.map((t) => createHuntCursor(t.axes.length));
    this.c1Cursors = alloc(config.c1Tables);
    this.c2Cursors = alloc(config.c2Tables);
    this.c3Cursors = alloc(config.c3Tables);
    this.clCursors = alloc(config.clTables);
    this.cmCursors = alloc(config.cmTables);
    this.cnCursors = alloc(config.cnTables);
    this.dampCursor = createHuntCursor(1);
    this.rbCursors = [createHuntCursor(2), createHuntCursor(2), createHuntCursor(2)];
  }

  private sumChannel(
    tables: readonly NdAeroTable[],
    cursors: readonly HuntCursor[],
    input: AeroEvalInput,
    omegaHat: number
  ): number {
    let sum = 0;
    for (let i = 0; i < tables.length; i++) {
      sum += evalNdTable(tables[i]!, input, omegaHat, cursors[i]!);
    }
    return sum;
  }

  public evaluateBodyCoeffs(input: AeroEvalInput, out: BodyAeroCoeffs): void {
    const damp = this.cfg.damping;
    const vMin = damp ? damp.vMinMS : 5.0;
    const vEff = Math.max(input.airspeedMS, vMin);
    const inv2V = 0.5 / vEff;
    const b2V = this.geometry.wingSpanM * inv2V;
    const c2V = this.geometry.meanChordM * inv2V;

    // 旋转天平无量纲角速率 Ω b / (2 max(V, vMin))
    const omegaMag = Math.hypot(input.pRadS, input.qRadS, input.rRadS);
    const omegaHat = omegaMag * b2V;

    let c1 = this.sumChannel(this.cfg.c1Tables, this.c1Cursors, input, omegaHat);
    let c2 = this.sumChannel(this.cfg.c2Tables, this.c2Cursors, input, omegaHat);
    let c3 = this.sumChannel(this.cfg.c3Tables, this.c3Cursors, input, omegaHat);
    let cl = this.sumChannel(this.cfg.clTables, this.clCursors, input, omegaHat);
    let cm = this.sumChannel(this.cfg.cmTables, this.cmCursors, input, omegaHat);
    let cn = this.sumChannel(this.cfg.cnTables, this.cnCursors, input, omegaHat);

    // 转换主表力系数至 FRD 体轴
    let cx: number;
    let cy: number;
    let cz: number;
    if (this.axes === 'body') {
      cx = c1;
      cy = c2;
      cz = c3;
    } else if (this.axes === 'stability') {
      // 稳定轴输入约定：c1 = C_D, c2 = C_Y, c3 = C_L -> F_s = [-C_D, C_Y, -C_L]
      this.forceTmp[0] = -c1;
      this.forceTmp[1] = c2;
      this.forceTmp[2] = -c3;
      stabilityToBody(this.forceBodyTmp, this.forceTmp, input.alphaRad);
      cx = this.forceBodyTmp[0]!;
      cy = this.forceBodyTmp[1]!;
      cz = this.forceBodyTmp[2]!;
    } else {
      // 气流轴输入约定：c1 = C_D, c2 = C_Y, c3 = C_L -> F_w = [-C_D, C_Y, -C_L]
      this.forceTmp[0] = -c1;
      this.forceTmp[1] = c2;
      this.forceTmp[2] = -c3;
      windToBody(this.forceBodyTmp, this.forceTmp, input.alphaRad, input.betaRad);
      cx = this.forceBodyTmp[0]!;
      cy = this.forceBodyTmp[1]!;
      cz = this.forceBodyTmp[2]!;
    }

    // 旋转阻尼导数（严格以 max(V, vMin) 做低速奇点保护）
    if (damp) {
      const aGrid = damp.alphaGridRad;
      const a = input.alphaRad;
      const pHat = input.pRadS * b2V;
      const qHat = input.qRadS * c2V;
      const rHat = input.rRadS * b2V;
      const aDotHat = input.alphaDotRadS * c2V;

      if (damp.cxq) cx += interp1D(aGrid, damp.cxq, a, this.dampCursor, 0) * qHat;
      if (damp.cyp) cy += interp1D(aGrid, damp.cyp, a, this.dampCursor, 0) * pHat;
      if (damp.cyr) cy += interp1D(aGrid, damp.cyr, a, this.dampCursor, 0) * rHat;
      if (damp.czq) cz += interp1D(aGrid, damp.czq, a, this.dampCursor, 0) * qHat;
      if (damp.clp) cl += interp1D(aGrid, damp.clp, a, this.dampCursor, 0) * pHat;
      if (damp.clr) cl += interp1D(aGrid, damp.clr, a, this.dampCursor, 0) * rHat;
      if (damp.cmq) cm += interp1D(aGrid, damp.cmq, a, this.dampCursor, 0) * qHat;
      if (damp.cmadot && !damp.cmAlphaDotMergedInCmq) {
        cm += interp1D(aGrid, damp.cmadot, a, this.dampCursor, 0) * aDotHat;
      }
      if (damp.cnp) cn += interp1D(aGrid, damp.cnp, a, this.dampCursor, 0) * pHat;
      if (damp.cnr) cn += interp1D(aGrid, damp.cnr, a, this.dampCursor, 0) * rHat;
    }

    // 可选旋转天平增量表
    const rb = this.cfg.rotaryBalance;
    if (rb) {
      if (rb.clTable) cl += evalNdTable(rb.clTable, input, omegaHat, this.rbCursors[0]);
      if (rb.cmTable) cm += evalNdTable(rb.cmTable, input, omegaHat, this.rbCursors[1]);
      if (rb.cnTable) cn += evalNdTable(rb.cnTable, input, omegaHat, this.rbCursors[2]);
    }

    out.cx = cx;
    out.cy = cy;
    out.cz = cz;
    out.cl = cl;
    out.cm = cm;
    out.cn = cn;
  }
}
