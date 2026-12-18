/**
 * 战机 100Hz 离散矢量飞控与控制分配器（FighterTvcFcs）。
 *
 * 架构严格遵循物理与控制彻底解耦契约：
 * - 仅在离散 100Hz (dt = 0.01s) 采样边界更新，步内向物理核严格 ZOH 保持；
 * - 零作弊外力：所有控制输出仅为气动舵面指令 (deltaE, deltaA, deltaR) 与多轴 TVC 喷口偏转角指令；
 * - 实时数值计算多发多轴喷口控制效能矩阵 B_tvc (3 x m)，自动适配 F-16 AVEN、
 *   F/A-18 HARV 满秩-3 双发偏流片、以及 Su-35 双发 ±32° 外倾秩-2 单平面喷口；
 * - 支持 5 种模式：normal / envelope_off / post_stall / spin_entry / spin_recovery。
 */

import { clampValue } from '../dynamics/Actuator.js';
import { createTvcNozzleEvaluation, type TvcNozzleEvaluation } from '../propulsion/TvcNozzle.js';
import type { BuiltTurbofanUnit } from '../schema/AssetLoader.js';
import type { AirframeAsset } from '../schema/assetSchemas.js';

export type FighterFcsMode =
  | 'normal'
  | 'envelope_off'
  | 'post_stall'
  | 'spin_entry'
  | 'spin_recovery';

export interface FighterPilotCommand {
  readonly mode: FighterFcsMode;
  /** 俯仰拉杆 [+1 满拉抬头, -1 满推低头] */
  readonly pitchStick: number;
  /** 滚转压杆 [+1 右滚, -1 左滚] */
  readonly rollStick: number;
  /** 偏航蹬舵 [+1 右偏, -1 左偏] */
  readonly yawPedal: number;
  /** 油门 [0, 1] */
  readonly throttle: number;
}

export interface FighterFcsStepInput {
  readonly dtSec: number;
  readonly pilot: FighterPilotCommand;
  readonly airspeedMS: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly mach: number;
  readonly dynamicPressurePa: number;
  readonly nzG: number;
  readonly omegaBodyRadS: Float64Array;
  readonly quat: Float64Array;
  readonly cgM: Float64Array;
  readonly inertiaDiagKgM2: Float64Array;
  /** 各台发动机当前毛推力 F_gross (N) */
  readonly engineGrossThrustsN: Float64Array;
}

export interface FighterFcsOutput {
  deltaECmdRad: number;
  deltaACmdRad: number;
  deltaRCmdRad: number;
  throttleCmd: number;
  /** 与 airframe.engines 一一对应的各喷口轴偏转角指令 (rad) */
  readonly nozzleAngleCmdsRad: Float64Array[];
}

export interface FighterTvcFcsSnapshot {
  readonly deltaETrimRad: number;
  readonly nzIntegral: number;
  readonly alphaIntegral: number;
  readonly prevMode: FighterFcsMode;
  readonly output: {
    readonly deltaECmdRad: number;
    readonly deltaACmdRad: number;
    readonly deltaRCmdRad: number;
    readonly throttleCmd: number;
    readonly nozzleAngleCmdsRad: readonly (readonly number[])[];
  };
}

const DEG2RAD = Math.PI / 180;

export class FighterTvcFcs {
  private readonly airframe: AirframeAsset;
  private readonly units: readonly BuiltTurbofanUnit[];
  private readonly totalNozzleAxes: number;
  private readonly axisLimitsMin: Float64Array;
  private readonly axisLimitsMax: Float64Array;

  // 离散内部状态（积分器与基准配平）
  private deltaETrimRad = 0;
  private nzIntegral = 0;
  private alphaIntegral = 0;
  private prevMode: FighterFcsMode = 'normal';

  // 预分配控制分配器工作区（热路径零堆分配）
  private readonly evalPlus: TvcNozzleEvaluation = createTvcNozzleEvaluation();
  private readonly evalMinus: TvcNozzleEvaluation = createTvcNozzleEvaluation();
  private readonly tmpDeflPerUnit: Float64Array[];
  /** 预计算单位毛推力下各喷口轴的中心差分力导数 dF_unit/d_delta (3 * M) 与铰接点位置 (3 * M) */
  private readonly axisUnitForceDeriv: Float64Array;
  private readonly axisHingePos: Float64Array;
  private readonly axisUnitIndex: Int32Array;
  private readonly BMat: Float64Array; // 3 x M
  private readonly AMat: Float64Array; // M x M
  private readonly rhsVec: Float64Array; // M
  private readonly solVec: Float64Array; // M
  private readonly desiredMomentTvc = new Float64Array(3);
  private readonly axisWeights = new Float64Array([1, 1, 1]);

  public readonly output: FighterFcsOutput;

  constructor(airframe: AirframeAsset, units: readonly BuiltTurbofanUnit[]) {
    this.airframe = airframe;
    this.units = units;

    let totalAxes = 0;
    const nozzleCmds: Float64Array[] = [];
    const tmpDefls: Float64Array[] = [];
    for (let i = 0; i < units.length; i++) {
      const nAx = units[i]!.nozzle.axisCount;
      totalAxes += nAx;
      nozzleCmds.push(new Float64Array(nAx));
      tmpDefls.push(new Float64Array(nAx));
    }
    this.totalNozzleAxes = totalAxes;
    this.tmpDeflPerUnit = tmpDefls;

    const mDim = Math.max(1, totalAxes);
    this.axisLimitsMin = new Float64Array(mDim);
    this.axisLimitsMax = new Float64Array(mDim);
    this.axisUnitForceDeriv = new Float64Array(3 * mDim);
    this.axisHingePos = new Float64Array(3 * mDim);
    this.axisUnitIndex = new Int32Array(mDim);

    const zeroCg = new Float64Array(3);
    const eps = 1e-4;
    const inv2Eps = 0.5 / eps;
    let k = 0;
    for (let i = 0; i < units.length; i++) {
      const nz = units[i]!.nozzle;
      const defl = tmpDefls[i]!;
      defl.fill(0);
      const hx = nz.hingePoint[0]!;
      const hy = nz.hingePoint[1]!;
      const hz = nz.hingePoint[2]!;
      for (let j = 0; j < nz.axisCount; j++) {
        const spec = nz.getAxisSpec(j);
        this.axisLimitsMin[k] = spec.minPos;
        this.axisLimitsMax[k] = spec.maxPos;
        this.axisUnitIndex[k] = i;
        this.axisHingePos[k * 3] = hx;
        this.axisHingePos[k * 3 + 1] = hy;
        this.axisHingePos[k * 3 + 2] = hz;

        // 喷口推力矢量严格与毛推力线性成比例，构造期预计算单位推力力导数，运行时按 (r_hinge - r_cg) × (F_gross * dF_unit) 精确合成
        defl[j] = eps;
        nz.evaluateInPlace(1.0, defl, zeroCg, this.evalPlus);
        defl[j] = -eps;
        nz.evaluateInPlace(1.0, defl, zeroCg, this.evalMinus);
        defl[j] = 0;

        this.axisUnitForceDeriv[k * 3] = (this.evalPlus.forceBodyN[0]! - this.evalMinus.forceBodyN[0]!) * inv2Eps;
        this.axisUnitForceDeriv[k * 3 + 1] = (this.evalPlus.forceBodyN[1]! - this.evalMinus.forceBodyN[1]!) * inv2Eps;
        this.axisUnitForceDeriv[k * 3 + 2] = (this.evalPlus.forceBodyN[2]! - this.evalMinus.forceBodyN[2]!) * inv2Eps;
        k++;
      }
    }

    this.BMat = new Float64Array(3 * mDim);
    this.AMat = new Float64Array(mDim * mDim);
    this.rhsVec = new Float64Array(mDim);
    this.solVec = new Float64Array(mDim);

    this.output = {
      deltaECmdRad: 0,
      deltaACmdRad: 0,
      deltaRCmdRad: 0,
      throttleCmd: 0.5,
      nozzleAngleCmdsRad: nozzleCmds
    };
  }

  public initializeTrim(deltaETrimRad: number, throttleTrim: number): void {
    this.deltaETrimRad = deltaETrimRad;
    this.nzIntegral = 0;
    this.alphaIntegral = 0;
    this.prevMode = 'normal';
    this.output.deltaECmdRad = deltaETrimRad;
    this.output.deltaACmdRad = 0;
    this.output.deltaRCmdRad = 0;
    this.output.throttleCmd = throttleTrim;
    for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
      this.output.nozzleAngleCmdsRad[i]!.fill(0);
    }
  }

  public exportSnapshot(): FighterTvcFcsSnapshot {
    const nozzleSnap: number[][] = [];
    for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
      nozzleSnap.push(Array.from(this.output.nozzleAngleCmdsRad[i]!));
    }
    return {
      deltaETrimRad: this.deltaETrimRad,
      nzIntegral: this.nzIntegral,
      alphaIntegral: this.alphaIntegral,
      prevMode: this.prevMode,
      output: {
        deltaECmdRad: this.output.deltaECmdRad,
        deltaACmdRad: this.output.deltaACmdRad,
        deltaRCmdRad: this.output.deltaRCmdRad,
        throttleCmd: this.output.throttleCmd,
        nozzleAngleCmdsRad: nozzleSnap
      }
    };
  }

  public importSnapshot(snapshot: FighterTvcFcsSnapshot): void {
    this.deltaETrimRad = snapshot.deltaETrimRad;
    this.nzIntegral = snapshot.nzIntegral;
    this.alphaIntegral = snapshot.alphaIntegral;
    this.prevMode = snapshot.prevMode;
    this.output.deltaECmdRad = snapshot.output.deltaECmdRad;
    this.output.deltaACmdRad = snapshot.output.deltaACmdRad;
    this.output.deltaRCmdRad = snapshot.output.deltaRCmdRad;
    this.output.throttleCmd = snapshot.output.throttleCmd;
    if (snapshot.output.nozzleAngleCmdsRad.length !== this.output.nozzleAngleCmdsRad.length) {
      throw new Error(
        `FighterTvcFcs nozzle unit count mismatch: expected ${this.output.nozzleAngleCmdsRad.length}, got ${snapshot.output.nozzleAngleCmdsRad.length}`
      );
    }
    for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
      const dst = this.output.nozzleAngleCmdsRad[i]!;
      const src = snapshot.output.nozzleAngleCmdsRad[i]!;
      if (src.length !== dst.length) {
        throw new Error(
          `FighterTvcFcs nozzle axis count mismatch at unit ${i}: expected ${dst.length}, got ${src.length}`
        );
      }
      for (let j = 0; j < dst.length; j++) {
        dst[j] = src[j]!;
      }
    }
  }

  /**
   * 零堆分配原地列主元高斯消元求解 AMat * solVec = rhsVec（含 1x1 与 2x2 解析闭式快路径）。
   */
  private solveLinearInPlace(n: number): boolean {
    const M = this.AMat;
    const rhs = this.rhsVec;
    const x = this.solVec;

    if (n === 1) {
      const a00 = M[0]!;
      if (Math.abs(a00) <= 1e-18 || !Number.isFinite(a00)) return false;
      x[0] = rhs[0]! / a00;
      return true;
    }

    if (n === 2) {
      const a00 = M[0]!;
      const a01 = M[1]!;
      const a10 = M[2]!;
      const a11 = M[3]!;
      const det = a00 * a11 - a01 * a10;
      if (Math.abs(det) <= 1e-18 || !Number.isFinite(det)) return false;
      const invDet = 1 / det;
      const b0 = rhs[0]!;
      const b1 = rhs[1]!;
      x[0] = (a11 * b0 - a01 * b1) * invDet;
      x[1] = (-a10 * b0 + a00 * b1) * invDet;
      return true;
    }

    for (let col = 0; col < n; col++) {
      let pivotRow = col;
      let maxAbs = Math.abs(M[col * n + col]!);
      for (let row = col + 1; row < n; row++) {
        const v = Math.abs(M[row * n + col]!);
        if (v > maxAbs) {
          maxAbs = v;
          pivotRow = row;
        }
      }
      if (maxAbs <= 1e-18 || !Number.isFinite(maxAbs)) {
        return false;
      }
      if (pivotRow !== col) {
        for (let j = col; j < n; j++) {
          const tmp = M[col * n + j]!;
          M[col * n + j] = M[pivotRow * n + j]!;
          M[pivotRow * n + j] = tmp;
        }
        const tmpRhs = rhs[col]!;
        rhs[col] = rhs[pivotRow]!;
        rhs[pivotRow] = tmpRhs;
      }

      const diag = M[col * n + col]!;
      for (let row = col + 1; row < n; row++) {
        const factor = M[row * n + col]! / diag;
        if (factor === 0) continue;
        M[row * n + col] = 0;
        for (let j = col + 1; j < n; j++) {
          M[row * n + j] = M[row * n + j]! - factor * M[col * n + j]!;
        }
        rhs[row] = rhs[row]! - factor * rhs[col]!;
      }
    }

    for (let row = n - 1; row >= 0; row--) {
      let sum = rhs[row]!;
      for (let j = row + 1; j < n; j++) {
        sum -= M[row * n + j]! * x[j]!;
      }
      x[row] = sum / M[row * n + row]!;
    }
    return true;
  }

  /**
   * 实时按预计算单位推力导数与瞬时质心合成 3xM 矢量力矩控制效能矩阵 B_tvc，
   * 并求解加权阻尼最小二乘：(B^T W B + lambda I) delta = B^T W M_des。
   */
  private allocateTvcMoments(
    desiredMomentNm: Float64Array,
    weights: Float64Array,
    cgM: Float64Array,
    engineGrossThrustsN: Float64Array
  ): void {
    const M = this.totalNozzleAxes;
    if (M === 0) return;

    const mx = desiredMomentNm[0]!;
    const my = desiredMomentNm[1]!;
    const mz = desiredMomentNm[2]!;
    if (mx === 0 && my === 0 && mz === 0) {
      for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
        this.output.nozzleAngleCmdsRad[i]!.fill(0);
      }
      return;
    }

    const cgX = cgM[0]!;
    const cgY = cgM[1]!;
    const cgZ = cgM[2]!;
    const B = this.BMat;
    const dF = this.axisUnitForceDeriv;
    const hPos = this.axisHingePos;
    const uIdxArr = this.axisUnitIndex;

    for (let col = 0; col < M; col++) {
      const thrustN = engineGrossThrustsN[uIdxArr[col]!] ?? 0;
      if (thrustN > 100) {
        const p3 = col * 3;
        const rx = hPos[p3]! - cgX;
        const ry = hPos[p3 + 1]! - cgY;
        const rz = hPos[p3 + 2]! - cgZ;
        const fx = dF[p3]! * thrustN;
        const fy = dF[p3 + 1]! * thrustN;
        const fz = dF[p3 + 2]! * thrustN;
        B[col] = ry * fz - rz * fy;
        B[M + col] = rz * fx - rx * fz;
        B[2 * M + col] = rx * fy - ry * fx;
      } else {
        B[col] = 0;
        B[M + col] = 0;
        B[2 * M + col] = 0;
      }
    }

    // 构造对称正则化法方程 (B^T W B + lambda I) x = B^T W M_des
    let maxDiag = 0;
    const A = this.AMat;
    const rhs = this.rhsVec;
    const wx = weights[0]!;
    const wy = weights[1]!;
    const wz = weights[2]!;

    for (let i = 0; i < M; i++) {
      const bi0 = B[i]!;
      const bi1 = B[M + i]!;
      const bi2 = B[2 * M + i]!;
      rhs[i] = wx * bi0 * mx + wy * bi1 * my + wz * bi2 * mz;

      const diagVal = wx * bi0 * bi0 + wy * bi1 * bi1 + wz * bi2 * bi2;
      A[i * M + i] = diagVal;
      if (diagVal > maxDiag) maxDiag = diagVal;

      for (let j = i + 1; j < M; j++) {
        const val = wx * bi0 * B[j]! + wy * bi1 * B[M + j]! + wz * bi2 * B[2 * M + j]!;
        A[i * M + j] = val;
        A[j * M + i] = val;
      }
    }

    if (maxDiag < 1e-3) {
      for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
        this.output.nozzleAngleCmdsRad[i]!.fill(0);
      }
      return;
    }

    // 温和 Tikhonov 阻尼防止奇异与抖振
    const lambda = Math.max(1e4, maxDiag * 1e-4);
    for (let i = 0; i < M; i++) {
      A[i * M + i] = A[i * M + i]! + lambda;
    }

    if (!this.solveLinearInPlace(M)) {
      for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
        this.output.nozzleAngleCmdsRad[i]!.fill(0);
      }
      return;
    }

    let idx = 0;
    for (let uIdx = 0; uIdx < this.units.length; uIdx++) {
      const outArr = this.output.nozzleAngleCmdsRad[uIdx]!;
      for (let aIdx = 0; aIdx < outArr.length; aIdx++) {
        outArr[aIdx] = clampValue(
          this.solVec[idx]!,
          this.axisLimitsMin[idx]!,
          this.axisLimitsMax[idx]!
        );
        idx++;
      }
    }
  }

  public step(input: FighterFcsStepInput): FighterFcsOutput {
    const dt = input.dtSec;
    const { pilot, alphaRad, betaRad, dynamicPressurePa, nzG, omegaBodyRadS } = input;
    const p = omegaBodyRadS[0]!;
    const q = omegaBodyRadS[1]!;
    const r = omegaBodyRadS[2]!;
    const Ixx = input.inertiaDiagKgM2[0]!;
    const Iyy = input.inertiaDiagKgM2[1]!;
    const Izz = input.inertiaDiagKgM2[2]!;

    const eSpec = this.airframe.actuators.elevator;
    const aSpec = this.airframe.actuators.aileron;
    const rSpec = this.airframe.actuators.rudder;
    const nzPosMax = this.airframe.nzLimit.positiveG;
    const nzNegMin = this.airframe.nzLimit.negativeG;

    // 模式切换时重置积分器，避免状态跳变冲击
    if (pilot.mode !== this.prevMode) {
      this.nzIntegral = 0;
      this.alphaIntegral = 0;
      this.prevMode = pilot.mode;
    }

    const stickP = clampValue(pilot.pitchStick, -1, 1);
    const stickR = clampValue(pilot.rollStick, -1, 1);
    const pedalY = clampValue(pilot.yawPedal, -1, 1);
    this.output.throttleCmd = clampValue(pilot.throttle, 0, 1);

    // 动压反比增益调度（以 qbar_ref = 22000 Pa 为基准）
    const qbarEff = Math.max(dynamicPressurePa, 1200);
    const qScaleLon = clampValue(22000 / qbarEff, 0.25, 2.4);
    const qScaleLat = clampValue(22000 / qbarEff, 0.25, 2.2);

    this.desiredMomentTvc.fill(0);
    this.axisWeights[0] = 0.5;
    this.axisWeights[1] = 2.0;
    this.axisWeights[2] = 1.5;

    let deltaE = this.deltaETrimRad;
    let deltaA = 0;
    let deltaR = 0;

    if (pilot.mode === 'envelope_off') {
      // 关闭包线保护：允许直接满偏气动舵进入真实深失速区（不加人工迎角限制）
      deltaE = stickP >= 0 ? stickP * eSpec.minPos : -stickP * eSpec.maxPos;
      // 保留极温和横航向阻尼防止纯纵向拉升中横向飘移
      deltaA = clampValue(stickR * aSpec.maxPos - 0.12 * p, aSpec.minPos, aSpec.maxPos);
      deltaR = clampValue(-pedalY * rSpec.maxPos + 0.18 * r, rSpec.minPos, rSpec.maxPos);
      // 关闭矢量辅助，纯测 NASA TP-1538 气动特性
      for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
        this.output.nozzleAngleCmdsRad[i]!.fill(0);
      }
    } else if (pilot.mode === 'post_stall') {
      // 70° 过失速矢量超机动模式：高带宽迎角跟踪 + Nz 硬包线保护 + TVC 主导力矩分配
      const alphaCmdRad = stickP >= 0 ? stickP * 76 * DEG2RAD : stickP * 12 * DEG2RAD;
      let qCmd = clampValue(2.6 * (alphaCmdRad - alphaRad), -1.6, 1.85);

      // 严格保护 nzLimit（留 0.45G 裕度防瞬态冲顶）
      const nzGuard = nzPosMax - 0.45;
      if (nzG > nzGuard && qCmd > 0) {
        const shrink = clampValue(1 - (nzG - nzGuard) / 0.45, 0, 1);
        qCmd *= shrink;
        if (nzG > nzPosMax - 0.15) {
          qCmd = Math.min(qCmd, -0.4);
        }
      }

      const qErr = qCmd - q;
      // 气动平尾协同抬头/低头
      deltaE = clampValue(this.deltaETrimRad - 0.85 * qErr - 0.5 * (alphaCmdRad - alphaRad), eSpec.minPos, eSpec.maxPos);
      // 横航向稳定阻尼（零侧滑/零滚转）
      const pCmd = stickR * 1.4;
      const rCmd = pedalY * 0.8;
      deltaA = clampValue(qScaleLat * (0.35 * (pCmd - p) - 0.3 * betaRad), aSpec.minPos, aSpec.maxPos);
      deltaR = clampValue(qScaleLat * (0.45 * (r - rCmd) - 0.5 * betaRad), rSpec.minPos, rSpec.maxPos);

      // 矢量推力力矩分配（优先俯仰与偏航稳定）
      this.desiredMomentTvc[0] = Ixx * (3.2 * (pCmd - p) - 0.8 * betaRad);
      this.desiredMomentTvc[1] = Iyy * (4.2 * qErr + 0.6 * (alphaCmdRad - alphaRad));
      this.desiredMomentTvc[2] = Izz * (3.2 * (rCmd - r) + 1.4 * betaRad);
      this.axisWeights[0] = 0.6;
      this.axisWeights[1] = 3.5;
      this.axisWeights[2] = 1.8;
      this.allocateTvcMoments(
        this.desiredMomentTvc,
        this.axisWeights,
        input.cgM,
        input.engineGrossThrustsN
      );
    } else if (pilot.mode === 'spin_entry') {
      // 尾旋进入模式（真实试飞员两段式进尾旋操纵，零作弊外力）：
      // 段 1（alpha < 40°）：先机翼水平满拉杆迅速突破失速，抑制低迎角侧滑过冲（防风标静稳定反向回弹）；
      // 段 2（alpha >= 40°）：维持 60° 深失速迎角，全量施加满顺向方向舵 + 满反副翼交叉舵（利用高迎角不利偏航与惯性耦合）
      const spinTargetAlphaRad = 62 * DEG2RAD;
      if (alphaRad < 40 * DEG2RAD) {
        deltaE = eSpec.minPos;
        deltaA = clampValue(-0.35 * p - 0.3 * betaRad, aSpec.minPos, aSpec.maxPos);
        deltaR = clampValue(-0.5 * betaRad, rSpec.minPos, rSpec.maxPos);
        this.desiredMomentTvc[0] = Ixx * (-2.0 * p);
        this.desiredMomentTvc[1] = Iyy * 3.5;
        this.desiredMomentTvc[2] = 0;
        this.axisWeights[0] = 0.5;
        this.axisWeights[1] = 3.0;
        this.axisWeights[2] = 0.5;
      } else {
        const qSpinCmd = clampValue(2.6 * (spinTargetAlphaRad - alphaRad), -1.2, 1.4);
        deltaE = clampValue(
          this.deltaETrimRad - 0.9 * (qSpinCmd - q) - 0.85 * (spinTargetAlphaRad - alphaRad),
          eSpec.minPos,
          eSpec.maxPos
        );
        // 100% 满顺方向舵（pedalY > 0 -> 右偏 +Cn -> deltaR = minPos）
        deltaR = pedalY >= 0 ? rSpec.minPos : rSpec.maxPos;
        // 100% 满反副翼交叉舵（右尾旋压满左副翼 deltaA = minPos，高迎角不利偏航叠加 +Cn）
        const crossRollDir = Math.abs(pedalY) > 0.1 ? -Math.sign(pedalY) : Math.sign(stickR);
        deltaA = crossRollDir < 0 ? aSpec.minPos : aSpec.maxPos;

        // 慢车喷口同向真实偏转（完全受当前慢车推力物理约束）
        this.desiredMomentTvc[0] = Ixx * 1.2 * crossRollDir;
        this.desiredMomentTvc[1] = Iyy * 2.8 * (qSpinCmd - q);
        this.desiredMomentTvc[2] = Izz * 4.5 * pedalY;
        this.axisWeights[0] = 0.35;
        this.axisWeights[1] = 1.6;
        this.axisWeights[2] = 4.0;
      }
      this.allocateTvcMoments(
        this.desiredMomentTvc,
        this.axisWeights,
        input.cgM,
        input.engineGrossThrustsN
      );
    } else if (pilot.mode === 'spin_recovery') {
      // 矢量尾旋改出模式：最高优先级制止偏航角速率 r，同步强力低头降迎角至 < 10°
      const targetAlphaRad = 7.5 * DEG2RAD;
      let qCmd: number;
      if (alphaRad > 16 * DEG2RAD) {
        qCmd = clampValue(-2.4 * (alphaRad - 10 * DEG2RAD), -1.7, 0.2);
      } else {
        // 迎角恢复后平滑锁定安全平飞迎角并阻尼俯仰速率
        qCmd = clampValue(1.8 * (targetAlphaRad - alphaRad), -0.8, 0.8);
      }

      const qErr = qCmd - q;
      const rErr = -r;
      const pErr = -p;

      // 气动全反舵（反偏航 + 压机头）
      deltaE = clampValue(this.deltaETrimRad - 0.9 * qErr + 0.7 * Math.max(0, alphaRad - 14 * DEG2RAD), eSpec.minPos, eSpec.maxPos);
      deltaR = clampValue(1.4 * r - 0.4 * betaRad, rSpec.minPos, rSpec.maxPos); // r > 0 -> deltaR > 0 -> 负 Cn 反偏航
      deltaA = clampValue(0.45 * pErr - 0.25 * betaRad, aSpec.minPos, aSpec.maxPos);

      // 矢量推力全力反偏航 + 压机头
      this.desiredMomentTvc[0] = Ixx * (3.5 * pErr);
      this.desiredMomentTvc[1] = Iyy * (4.5 * qErr);
      this.desiredMomentTvc[2] = Izz * (6.0 * rErr + 1.0 * betaRad);
      this.axisWeights[0] = 0.35;
      this.axisWeights[1] = 2.2;
      this.axisWeights[2] = 4.5;
      this.allocateTvcMoments(
        this.desiredMomentTvc,
        this.axisWeights,
        input.cgM,
        input.engineGrossThrustsN
      );
    } else {
      // normal 模式：
      // 若当前处于高迎角过失速区（例如刚从 post_stall 70° 切回 normal），先执行高优先级过失速改出
      if (alphaRad > 20 * DEG2RAD) {
        this.nzIntegral = 0;
        const qCmd = clampValue(-2.5 * (alphaRad - 9 * DEG2RAD), -1.75, 0.15);
        const qErr = qCmd - q;

        // 气动平尾强推杆低头 + TVC 协同低头
        deltaE = clampValue(
          this.deltaETrimRad + 0.9 * (alphaRad - 10 * DEG2RAD) - 0.65 * qErr,
          eSpec.minPos,
          eSpec.maxPos
        );
        deltaA = clampValue(qScaleLat * (-0.35 * p - 0.25 * betaRad), aSpec.minPos, aSpec.maxPos);
        deltaR = clampValue(qScaleLat * (0.45 * r - 0.45 * betaRad), rSpec.minPos, rSpec.maxPos);

        this.desiredMomentTvc[0] = Ixx * (-3.0 * p);
        this.desiredMomentTvc[1] = Iyy * (4.5 * qErr);
        this.desiredMomentTvc[2] = Izz * (-3.0 * r + 1.0 * betaRad);
        this.axisWeights[0] = 0.4;
        this.axisWeights[1] = 3.5;
        this.axisWeights[2] = 1.5;
        this.allocateTvcMoments(
          this.desiredMomentTvc,
          this.axisWeights,
          input.cgM,
          input.engineGrossThrustsN
        );
      } else {
        // 标准电传 Nz-q PI 跟踪律（带迎角包线保护与抗饱和积分）
        let nzCmd =
          stickP >= 0
            ? 1.0 + stickP * (nzPosMax - 1.0)
            : 1.0 + stickP * (1.0 - nzNegMin);

        // 迎角软限幅保护（正常模式限制迎角不超过 ~22.5°）
        const alphaProtectStart = 17.5 * DEG2RAD;
        const alphaProtectMax = 22.5 * DEG2RAD;
        let alphaPenalty = 0;
        if (alphaRad > alphaProtectStart) {
          const frac = clampValue(
            (alphaRad - alphaProtectStart) / (alphaProtectMax - alphaProtectStart),
            0,
            1.5
          );
          if (nzCmd > 1.0) {
            nzCmd = 1.0 + (nzCmd - 1.0) * Math.max(0, 1 - frac);
          }
          alphaPenalty = 0.22 * frac;
        }

        // 推力矢量在常规高机动/低动压下仅轻微辅助阻尼，主控由气动舵面完成
        const nzErr = nzCmd - nzG;

        // 动压归一化 PI + 俯仰速率阻尼（对 F-16 Ma 0.85/3km 9G 阶跃给出 <0.1G 稳态误差）
        const kpNz = 0.024 * qScaleLon;
        const kiNz = 0.072 * qScaleLon;
        const kq = 0.34 * Math.sqrt(qScaleLon);

        // 试算未限幅舵偏，仅在未同向饱和时积分（条件抗饱和）
        const rawDeltaE =
          this.deltaETrimRad - (kpNz * nzErr + kiNz * this.nzIntegral - kq * q) + alphaPenalty;
        const satLow = rawDeltaE <= eSpec.minPos + 1e-4;
        const satHigh = rawDeltaE >= eSpec.maxPos - 1e-4;
        if (!((satLow && nzErr > 0) || (satHigh && nzErr < 0))) {
          this.nzIntegral = clampValue(this.nzIntegral + nzErr * dt, -6.0, 6.0);
        }

        deltaE = clampValue(
          this.deltaETrimRad - (kpNz * nzErr + kiNz * this.nzIntegral - kq * q) + alphaPenalty,
          eSpec.minPos,
          eSpec.maxPos
        );

        // 滚转速率指令与偏航阻尼/协调转弯
        const pCmd = stickR * 2.4;
        deltaA = clampValue(
          qScaleLat * (0.24 * (pCmd - p) - 0.18 * betaRad),
          aSpec.minPos,
          aSpec.maxPos
        );
        deltaR = clampValue(
          qScaleLat * (0.38 * r - 0.55 * betaRad - 0.35 * pedalY),
          rSpec.minPos,
          rSpec.maxPos
        );

        // 常规飞行时若处于低速高迎角刚改出区间（alpha > 12° 或 |q| > 15°/s），轻微启用 TVC 阻尼平滑收敛
        if (this.totalNozzleAxes > 0 && (alphaRad > 12 * DEG2RAD || Math.abs(q) > 0.25)) {
          this.desiredMomentTvc[0] = Ixx * (1.2 * (pCmd - p));
          this.desiredMomentTvc[1] = Iyy * (-1.5 * q);
          this.desiredMomentTvc[2] = Izz * (-1.5 * r + 0.5 * betaRad);
          this.allocateTvcMoments(
            this.desiredMomentTvc,
            this.axisWeights,
            input.cgM,
            input.engineGrossThrustsN
          );
        } else {
          for (let i = 0; i < this.output.nozzleAngleCmdsRad.length; i++) {
            this.output.nozzleAngleCmdsRad[i]!.fill(0);
          }
        }
      }
    }

    void this.alphaIntegral;

    this.output.deltaECmdRad = deltaE;
    this.output.deltaACmdRad = deltaA;
    this.output.deltaRCmdRad = deltaR;
    return this.output;
  }
}
