/**
 * 超声速验证弹 200Hz 离散三回路自动驾驶仪（ThreeLoopAutopilot）。
 *
 * 经典三回路拓扑（俯仰 + 偏航解耦三回路 + 滚转速率阻尼回路）：
 * - 在线按当前动压 qbar、马赫数 M、质量 m、惯量 Iyy/Izz 与火箭推力 T(h) 计算
 *   局部气动+燃气舵联合控制效能 (Z_alpha, M_alpha, M_q, M_delta)；
 * - 燃气舵熄火瞬间 T -> 0，总控制效能自动无扰切换为纯气动尾翼效能；
 * - 稳态直流增益 K_dc = 1 + 1/(K_A * V) 精确消除常值加速度指令静差，
 *   配合临界阻尼内环确保法向加速度阶跃超调 < 20%、调节时间 <= 1.2s。
 */

import { compute3DWingLiftSlope } from '../aero/AnalyticalSupersonic.js';
import { clampValue } from '../dynamics/Actuator.js';
import type { SolidRocketEngineAsset, VehicleAsset } from '../schema/assetSchemas.js';

export interface VehicleAutopilotAccelCommand {
  /** FRD 机体系期望法向加速度 a_z_cmd (m/s^2)，负值表示向上拉升（+Nz） */
  readonly normalAccelCmdMS2: number;
  /** FRD 机体系期望侧向加速度 a_y_cmd (m/s^2)，正值表示向右转弯 */
  readonly lateralAccelCmdMS2: number;
  /** 期望滚转角速率 p_cmd (rad/s) */
  readonly rollRateCmdRadS: number;
}

export interface ThreeLoopAutopilotStepInput {
  readonly dtSec: number;
  readonly command: VehicleAutopilotAccelCommand;
  /** 传感器测得 FRD 机体系比力/加速度 [ax, ay, az] (m/s^2) */
  readonly accelBodyMS2: Float64Array;
  readonly omegaBodyRadS: Float64Array;
  readonly airspeedMS: number;
  readonly mach: number;
  readonly dynamicPressurePa: number;
  readonly massKg: number;
  readonly inertiaDiagKgM2: Float64Array;
  readonly cgXM: number;
  /** 可选完整瞬时质心坐标 [x_cg, y_cg, z_cg] (m)，省略时按 [cgXM, 0, 0] 处理 */
  readonly cgM?: Float64Array;
  /** 当前固体火箭有效推力 T(h) (N)，熄火时为 0 */
  readonly rocketThrustN: number;
}

export interface ThreeLoopAutopilotOutput {
  deltaECmdRad: number;
  deltaRCmdRad: number;
  deltaACmdRad: number;
  /** 燃气舵偏转指令数组（按引擎资产 vanes 顺序，无燃气舵为空数组） */
  readonly jetVaneCmdsRad: Float64Array;
}

export interface ThreeLoopAutopilotSnapshot {
  readonly pitchInt: number;
  readonly yawInt: number;
  readonly filteredAnMS2: number;
  readonly filteredAyMS2: number;
  readonly filterInitialized: boolean;
  readonly output: {
    readonly deltaECmdRad: number;
    readonly deltaRCmdRad: number;
    readonly deltaACmdRad: number;
    readonly jetVaneCmdsRad: readonly number[];
  };
}

export interface ThreeLoopAutopilotConfig {
  readonly vehicle: VehicleAsset;
  readonly engineAsset?: SolidRocketEngineAsset;
  /** 目标闭环带宽上限 (rad/s)，默认 11.0 */
  readonly targetBandwidthRadS?: number;
  /** 内环阻尼比，默认 0.85 */
  readonly innerDampingRatio?: number;
}

export class ThreeLoopAutopilot {
  public readonly vehicle: VehicleAsset;
  private readonly engineAsset?: SolidRocketEngineAsset;
  private readonly targetBandwidthRadS: number;
  private readonly innerDampingRatio: number;

  // 俯仰与偏航三回路中环积分器状态（200Hz 离散更新）
  private pitchInt = 0;
  private yawInt = 0;

  // 陀螺加速度二阶低通/滤波记忆（轻微平滑 Dryden 湍流高频尖峰，不影响阶跃响应速度）
  private filteredAnMS2 = 0;
  private filteredAyMS2 = 0;
  private filterInitialized = false;

  // 热路径预分配工作区与不变气动/燃气舵常量缓存（零堆分配）
  private readonly finWingSpec: {
    readonly aspectRatio: number;
    readonly halfChordSweepRad: number;
    readonly thicknessRatio: number;
    readonly cd0Subsonic: number;
    readonly waveDragPeak: number;
    readonly oswaldE: number;
  };
  private readonly refS: number;
  private readonly refD: number;
  private readonly refSRefD2Cmq: number;
  private readonly refSRefD2Cnr: number;
  private readonly areaScale: number;
  private readonly nielsenBW: number;
  private readonly cnAlphaBody: number;
  private readonly cnDeltaFactor: number;
  private readonly rollArmFactor: number;
  private readonly maxPitchRad: number;
  private readonly maxYawRad: number;
  private readonly vaneCount: number;
  private readonly vaneUnitFx: Float64Array;
  private readonly vaneUnitFy: Float64Array;
  private readonly vaneUnitFz: Float64Array;
  private readonly vanePosX: Float64Array;
  private readonly vanePosY: Float64Array;
  private readonly vanePosZ: Float64Array;
  private readonly vaneLiftGainK: Float64Array;
  private readonly vaneMinPos: Float64Array;
  private readonly vaneMaxPos: Float64Array;
  private readonly vaneValid: Uint8Array;
  private readonly vaneMxUnit: Float64Array;
  private readonly vaneMyUnit: Float64Array;
  private readonly vaneMzUnit: Float64Array;
  private readonly channelScratch = { uPos: 0, nextInt: 0 };

  public readonly output: ThreeLoopAutopilotOutput;

  constructor(config: ThreeLoopAutopilotConfig) {
    this.vehicle = config.vehicle;
    this.engineAsset = config.engineAsset;
    this.targetBandwidthRadS = config.targetBandwidthRadS ?? 11.0;
    this.innerDampingRatio = config.innerDampingRatio ?? 0.85;

    const aero = config.vehicle.slenderBodyAero;
    const fin = aero.finSet;
    this.finWingSpec = {
      aspectRatio: fin.aspectRatio,
      halfChordSweepRad: fin.halfChordSweepRad,
      thicknessRatio: 0.04,
      cd0Subsonic: 0.01,
      waveDragPeak: 0.02,
      oswaldE: 0.8
    };

    this.refS = aero.refAreaM2;
    this.refD = config.vehicle.refGeometry.d ?? config.vehicle.refGeometry.cbar;
    this.refSRefD2Cmq = this.refS * this.refD * this.refD * aero.cmq;
    this.refSRefD2Cnr = this.refS * this.refD * this.refD * aero.cnr;
    this.areaScale = fin.exposedAreaM2 / this.refS;
    this.nielsenBW = fin.kWingOnBody + fin.kBodyOnWing;
    this.cnAlphaBody = 2.0 * (aero.baseAreaM2 / this.refS);
    this.cnDeltaFactor = this.areaScale * fin.kControlTotal * fin.finControlAreaRatio;
    this.rollArmFactor = this.refS * fin.rollMomentArmM;
    this.maxPitchRad = Math.min(
      Math.abs(config.vehicle.finActuators.pitch.minPos),
      Math.abs(config.vehicle.finActuators.pitch.maxPos)
    );
    this.maxYawRad = Math.min(
      Math.abs(config.vehicle.finActuators.yaw.minPos),
      Math.abs(config.vehicle.finActuators.yaw.maxPos)
    );

    const vanes = config.engineAsset?.jetVanes?.vanes;
    const vaneCount = vanes?.length ?? 0;
    this.vaneCount = vaneCount;
    this.vaneUnitFx = new Float64Array(vaneCount);
    this.vaneUnitFy = new Float64Array(vaneCount);
    this.vaneUnitFz = new Float64Array(vaneCount);
    this.vanePosX = new Float64Array(vaneCount);
    this.vanePosY = new Float64Array(vaneCount);
    this.vanePosZ = new Float64Array(vaneCount);
    this.vaneLiftGainK = new Float64Array(vaneCount);
    this.vaneMinPos = new Float64Array(vaneCount);
    this.vaneMaxPos = new Float64Array(vaneCount);
    this.vaneValid = new Uint8Array(vaneCount);
    this.vaneMxUnit = new Float64Array(vaneCount);
    this.vaneMyUnit = new Float64Array(vaneCount);
    this.vaneMzUnit = new Float64Array(vaneCount);

    if (vanes) {
      for (let i = 0; i < vaneCount; i++) {
        const v = vanes[i]!;
        const fNorm = Math.hypot(v.forceAxis[0], v.forceAxis[1], v.forceAxis[2]);
        if (fNorm > 1e-12) {
          const invF = 1 / fNorm;
          this.vaneUnitFx[i] = v.forceAxis[0] * invF;
          this.vaneUnitFy[i] = v.forceAxis[1] * invF;
          this.vaneUnitFz[i] = v.forceAxis[2] * invF;
          this.vaneValid[i] = 1;
        }
        this.vanePosX[i] = v.positionM[0];
        this.vanePosY[i] = v.positionM[1];
        this.vanePosZ[i] = v.positionM[2];
        this.vaneLiftGainK[i] = v.liftGainK;
        this.vaneMinPos[i] = v.actuator.minPos;
        this.vaneMaxPos[i] = v.actuator.maxPos;
      }
    }

    this.output = {
      deltaECmdRad: 0,
      deltaRCmdRad: 0,
      deltaACmdRad: 0,
      jetVaneCmdsRad: new Float64Array(vaneCount)
    };
  }

  public reset(): void {
    this.pitchInt = 0;
    this.yawInt = 0;
    this.filteredAnMS2 = 0;
    this.filteredAyMS2 = 0;
    this.filterInitialized = false;
    this.output.deltaECmdRad = 0;
    this.output.deltaRCmdRad = 0;
    this.output.deltaACmdRad = 0;
    this.output.jetVaneCmdsRad.fill(0);
  }

  public exportSnapshot(): ThreeLoopAutopilotSnapshot {
    return {
      pitchInt: this.pitchInt,
      yawInt: this.yawInt,
      filteredAnMS2: this.filteredAnMS2,
      filteredAyMS2: this.filteredAyMS2,
      filterInitialized: this.filterInitialized,
      output: {
        deltaECmdRad: this.output.deltaECmdRad,
        deltaRCmdRad: this.output.deltaRCmdRad,
        deltaACmdRad: this.output.deltaACmdRad,
        jetVaneCmdsRad: Array.from(this.output.jetVaneCmdsRad)
      }
    };
  }

  public importSnapshot(snapshot: ThreeLoopAutopilotSnapshot): void {
    this.pitchInt = snapshot.pitchInt;
    this.yawInt = snapshot.yawInt;
    this.filteredAnMS2 = snapshot.filteredAnMS2;
    this.filteredAyMS2 = snapshot.filteredAyMS2;
    this.filterInitialized = snapshot.filterInitialized;
    this.output.deltaECmdRad = snapshot.output.deltaECmdRad;
    this.output.deltaRCmdRad = snapshot.output.deltaRCmdRad;
    this.output.deltaACmdRad = snapshot.output.deltaACmdRad;
    if (snapshot.output.jetVaneCmdsRad.length !== this.output.jetVaneCmdsRad.length) {
      throw new Error(
        `ThreeLoopAutopilot jet vane count mismatch: expected ${this.output.jetVaneCmdsRad.length}, got ${snapshot.output.jetVaneCmdsRad.length}`
      );
    }
    for (let i = 0; i < this.output.jetVaneCmdsRad.length; i++) {
      this.output.jetVaneCmdsRad[i] = snapshot.output.jetVaneCmdsRad[i]!;
    }
  }

  /**
   * 单通道（俯仰或偏航）在线极点配置三回路离散求解（结果原地写入 this.channelScratch，零堆分配）。
   * 约定：aCmdPos > 0 对应正向机动加速度，ratePos > 0 对应同向角速率，
   * uPos > 0 对应产生正向角加速度 (+M_u * uPos) 的等效正舵偏（俯仰即 -deltaE，偏航即 -deltaR）。
   */
  private solveChannel(
    aCmdPos: number,
    aMeasPos: number,
    ratePos: number,
    V: number,
    zAlpha: number, // > 0, m/(s^2*rad)
    mAlpha: number, // > 0 (静稳定恢复刚度), 1/s^2
    mRate: number, // < 0 (自然气动阻尼), 1/s
    mCtrl: number, // > 0 (正等效舵偏单位角加速度), 1/s^2
    uMaxRad: number,
    dtSec: number,
    curInt: number
  ): void {
    if (mCtrl < 1.0) {
      this.channelScratch.uPos = 0;
      this.channelScratch.nextInt = curInt * 0.95;
      return;
    }

    // 1. 弹体固有频率与内环合成阻尼（提升至目标临界/过阻尼）
    const omegaAf = Math.sqrt(Math.max(mAlpha, 9.0));
    const omegaInner = Math.max(omegaAf, 14.0);
    const desiredDamp = 2 * this.innerDampingRatio * omegaInner;
    const kr = clampValue((desiredDamp + mRate) / mCtrl, 0.004, 0.35);

    // 2. 外环加速度增益 K_A 与中环积分频率 omega_I
    // 兼顾：超调 < 20%（目标 ~5-10%）、调节时间 <= 1.2s（目标 ~0.45-0.65s）、抗 Dryden 湍流
    const omegaCr = clampValue(Math.min(this.targetBandwidthRadS, 0.38 * omegaInner), 3.5, 12.0);
    const zEff = Math.max(zAlpha, 25.0);
    const ka = clampValue(omegaCr / zEff, 0.0025, 0.09);

    // 精确前馈稳态无静差系数：稳态时 rate_ss = a_ss / V
    const kdc = 1 + 1 / Math.max(ka * Math.max(V, 40.0), 0.1);

    // 中环积分频率与弹体恢复刚度匹配，保证开环相位裕度 > 65 deg
    const omegaI = clampValue(
      (omegaAf * omegaAf) / Math.max(kr * mCtrl, 20.0) * 1.15,
      4.5,
      26.0
    );

    // 3. 经典三回路离散推进（带抗饱和保护）
    const rateCmd = ka * (kdc * aCmdPos - aMeasPos);
    const intErr = rateCmd - ratePos;

    // 试算控制输出以判断抗饱和
    const trialInt = curInt + omegaI * intErr * dtSec;
    const rawU = kr * (trialInt - ratePos);

    let nextInt = trialInt;
    const saturatedHigh = rawU > uMaxRad && intErr > 0;
    const saturatedLow = rawU < -uMaxRad && intErr < 0;
    if (saturatedHigh || saturatedLow) {
      nextInt = curInt;
    }
    const maxInt = uMaxRad / Math.max(kr, 1e-4) + 3.0;
    nextInt = clampValue(nextInt, -maxInt, maxInt);

    this.channelScratch.uPos = clampValue(kr * (nextInt - ratePos), -uMaxRad, uMaxRad);
    this.channelScratch.nextInt = nextInt;
  }

  public step(input: ThreeLoopAutopilotStepInput): ThreeLoopAutopilotOutput {
    const dt = input.dtSec;
    const aero = this.vehicle.slenderBodyAero;
    const fin = aero.finSet;
    const qbar = Math.max(input.dynamicPressurePa, 50);
    const V = Math.max(input.airspeedMS, 30);
    const m = Math.max(input.massKg, 1);
    const Ixx = Math.max(input.inertiaDiagKgM2[0]!, 0.05);
    const Iyy = Math.max(input.inertiaDiagKgM2[1]!, 1);
    const Izz = Math.max(input.inertiaDiagKgM2[2]!, 1);
    const refS = this.refS;
    const cgX = input.cgM ? input.cgM[0]! : input.cgXM;
    const cgY = input.cgM ? input.cgM[1]! : 0;
    const cgZ = input.cgM ? input.cgM[2]! : 0;

    // 1. 在线估算瞬时弹体气动导数 (Z_alpha, M_alpha, M_q, M_delta_aero)
    const wingSlope = compute3DWingLiftSlope(input.mach, this.finWingSpec);
    const cnAlphaFin = wingSlope * this.areaScale * this.nielsenBW;
    const cnAlphaTotal = this.cnAlphaBody + cnAlphaFin;
    const cnDeltaFin = wingSlope * this.cnDeltaFactor;

    const armBody = aero.bodyCpFromRefM - cgX;
    const armFin = fin.cpFromRefM - cgX; // < 0 (尾翼在质心后)

    const qbarS = qbar * refS;
    // 法向力导数 Z_alpha > 0 (m/(s^2*rad))
    const zAlpha = (qbarS * cnAlphaTotal) / m;

    // 静稳定恢复刚度 M_alpha > 0 (1/s^2)（正迎角产生低头恢复力矩）
    const momentAlphaSlope = qbarS * (cnAlphaFin * (-armFin) - this.cnAlphaBody * armBody);
    const mAlphaY = Math.max(momentAlphaSlope / Iyy, 4.0);
    const mAlphaZ = Math.max(momentAlphaSlope / Izz, 4.0);

    // 气动旋转阻尼导数 (< 0)
    const inv2VEff = 0.5 / Math.max(V, aero.vMinMS);
    const mRateY = (qbar * this.refSRefD2Cmq * inv2VEff) / Iyy;
    const mRateZ = (qbar * this.refSRefD2Cnr * inv2VEff) / Izz;

    // 气动舵面单位偏转角加速度 > 0
    const aeroMomentPerRad = qbarS * (-armFin) * cnDeltaFin;
    const mAeroCtrlY = aeroMomentPerRad / Iyy;
    const mAeroCtrlZ = aeroMomentPerRad / Izz;

    // 2. 若装有燃气舵且火箭正在燃烧，单遍计算并缓存 (positionM - cgM) × unitForceAxis（供效能与混控复用）
    let mVaneCtrlY = 0;
    let mVaneCtrlZ = 0;
    const vaneCount = this.vaneCount;
    const hasActiveVanes = vaneCount > 0 && input.rocketThrustN > 10;
    if (hasActiveVanes) {
      const thrustN = input.rocketThrustN;
      const includeInCtrlEff = vaneCount >= 4;
      for (let i = 0; i < vaneCount; i++) {
        if (!this.vaneValid[i]) {
          this.vaneMxUnit[i] = 0;
          this.vaneMyUnit[i] = 0;
          this.vaneMzUnit[i] = 0;
          continue;
        }
        const fx = this.vaneUnitFx[i]!;
        const fy = this.vaneUnitFy[i]!;
        const fz = this.vaneUnitFz[i]!;
        const rx = this.vanePosX[i]! - cgX;
        const ry = this.vanePosY[i]! - cgY;
        const rz = this.vanePosZ[i]! - cgZ;
        const mxUnit = ry * fz - rz * fy;
        const myUnit = rz * fx - rx * fz;
        const mzUnit = rx * fy - ry * fx;
        this.vaneMxUnit[i] = mxUnit;
        this.vaneMyUnit[i] = myUnit;
        this.vaneMzUnit[i] = mzUnit;
        if (includeInCtrlEff) {
          const fPerRad = this.vaneLiftGainK[i]! * thrustN;
          if (Math.abs(myUnit) > 1e-6) {
            mVaneCtrlY += (Math.abs(myUnit) * fPerRad) / Iyy;
          }
          if (Math.abs(mzUnit) > 1e-6) {
            mVaneCtrlZ += (Math.abs(mzUnit) * fPerRad) / Izz;
          }
        }
      }
    }

    const totalCtrlY = mAeroCtrlY + mVaneCtrlY;
    const totalCtrlZ = mAeroCtrlZ + mVaneCtrlZ;

    // 3. 测量信号轻度一阶抗混叠滤波（tau_f = 0.015s，压制高频湍流尖峰且相位滞后极小）
    const rawAn = -input.accelBodyMS2[2]!; // FRD -Z 向上为正
    const rawAy = input.accelBodyMS2[1]!; // FRD +Y 向右为正
    if (!this.filterInitialized) {
      this.filteredAnMS2 = rawAn;
      this.filteredAyMS2 = rawAy;
      this.filterInitialized = true;
    } else {
      const alphaF = clampValue(dt / (0.015 + dt), 0, 1);
      this.filteredAnMS2 += alphaF * (rawAn - this.filteredAnMS2);
      this.filteredAyMS2 += alphaF * (rawAy - this.filteredAyMS2);
    }

    // 俯仰通道三回路求解（a_n = -a_z > 0 向上，uPitch = -deltaE）
    this.solveChannel(
      -input.command.normalAccelCmdMS2,
      this.filteredAnMS2,
      input.omegaBodyRadS[1]!,
      V,
      zAlpha,
      mAlphaY,
      mRateY,
      totalCtrlY,
      this.maxPitchRad,
      dt,
      this.pitchInt
    );
    this.pitchInt = this.channelScratch.nextInt;
    const deltaE = clampValue(
      -this.channelScratch.uPos,
      this.vehicle.finActuators.pitch.minPos,
      this.vehicle.finActuators.pitch.maxPos
    );

    // 偏航通道三回路求解（a_y > 0 向右，uYaw = -deltaR）
    this.solveChannel(
      input.command.lateralAccelCmdMS2,
      this.filteredAyMS2,
      input.omegaBodyRadS[2]!,
      V,
      zAlpha,
      mAlphaZ,
      mRateZ,
      totalCtrlZ,
      this.maxYawRad,
      dt,
      this.yawInt
    );
    this.yawInt = this.channelScratch.nextInt;
    const deltaR = clampValue(
      -this.channelScratch.uPos,
      this.vehicle.finActuators.yaw.minPos,
      this.vehicle.finActuators.yaw.maxPos
    );

    // 滚转稳定阻尼回路（deltaA > 0 右滚）
    const rollCtrlEff = (qbar * this.rollArmFactor * cnDeltaFin) / Ixx;
    const kpRoll = clampValue(12.0 / Math.max(rollCtrlEff, 20.0), 0.015, 0.25);
    const deltaA = clampValue(
      kpRoll * (input.command.rollRateCmdRadS - input.omegaBodyRadS[0]!),
      this.vehicle.finActuators.roll.minPos,
      this.vehicle.finActuators.roll.maxPos
    );

    this.output.deltaECmdRad = deltaE;
    this.output.deltaRCmdRad = deltaR;
    this.output.deltaACmdRad = deltaA;

    // 4. 燃气舵协同混控：直接复用第 2 步缓存的 (positionM - cgM) × forceAxis 极性
    const vaneOut = this.output.jetVaneCmdsRad;
    if (vaneCount > 0) {
      if (hasActiveVanes) {
        const uPitchDesired = -deltaE;
        const uYawDesired = -deltaR;
        const uRollDesired = deltaA;
        for (let i = 0; i < vaneCount; i++) {
          if (!this.vaneValid[i]) {
            vaneOut[i] = 0;
            continue;
          }
          const mxUnit = this.vaneMxUnit[i]!;
          const myUnit = this.vaneMyUnit[i]!;
          const mzUnit = this.vaneMzUnit[i]!;
          let cmd = 0;
          if (Math.abs(myUnit) > 1e-6) {
            cmd += Math.sign(myUnit) * uPitchDesired;
          }
          if (Math.abs(mzUnit) > 1e-6) {
            cmd += Math.sign(mzUnit) * uYawDesired;
          }
          if (Math.abs(mxUnit) > 1e-6) {
            cmd += 0.5 * Math.sign(mxUnit) * uRollDesired;
          }
          vaneOut[i] = clampValue(cmd, this.vaneMinPos[i]!, this.vaneMaxPos[i]!);
        }
      } else {
        vaneOut.fill(0);
      }
    }

    return this.output;
  }
}
