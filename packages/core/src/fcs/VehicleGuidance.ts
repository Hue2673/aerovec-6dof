/**
 * 超声速验证弹多阶段制导律（VehicleGuidance）。
 *
 * 支持两种经典教学制导模式：
 * - direct_apn：近距高敏捷三维增广比例导引（APN）+ 离轴大转弯切入 + t_go 末段冻结；
 * - loft_then_apn：中段能量管理高抛爬升（Loft）+ 末段无动力滑翔三维 APN + t_go 冻结。
 */

import { ISA_G0 as G0 } from '../atmosphere/ISA1976.js';
import { clampValue } from '../dynamics/Actuator.js';
import { quatRotateNedToBody } from '../math/quat.js';
import { createVec3, vec3Cross, vec3Dot, vec3Norm } from '../math/vec3.js';
import type { TrackerMeasurement } from '../sensors/TrackerSensor.js';
import type { VehicleAutopilotAccelCommand } from './ThreeLoopAutopilot.js';

export type VehicleGuidanceMode = 'direct_apn' | 'loft_then_apn' | 'manual_accel';

export interface VehicleGuidanceConfig {
  readonly mode: VehicleGuidanceMode;
  /** 导航比 N'，默认 4.0 */
  readonly navGain?: number;
  /** 最大横向/法向指令过载上限 (G) */
  readonly maxAccelG: number;
  /** 末段指令冻结时间门限 t_go (s)，默认 0.12s */
  readonly tGoFreezeSec?: number;
  /** 中段高抛爬升目标弹道倾角 (rad)，默认 20° */
  readonly loftPitchRad?: number;
  /** 退出高抛切入末段 APN 的剩余距离门限 (m)，默认 11500m */
  readonly loftExitRangeM?: number;
}

export interface VehicleGuidanceInput {
  readonly timeSinceLaunchSec: number;
  readonly guidanceActive: boolean;
  readonly selfPosNedM: Float64Array;
  readonly selfVelNedMS: Float64Array;
  readonly selfQuat: Float64Array;
  readonly tracker: TrackerMeasurement;
  /** 可选目标估计加速度 (NED, m/s^2)，供 APN 增广项使用 */
  readonly targetAccelEstNedMS2?: Float64Array;
}

export interface MutableVehicleAutopilotAccelCommand {
  normalAccelCmdMS2: number;
  lateralAccelCmdMS2: number;
  rollRateCmdRadS: number;
}

export interface VehicleGuidanceSnapshot {
  readonly frozen: boolean;
  readonly lastNormalCmdMS2: number;
  readonly lastLateralCmdMS2: number;
  readonly output: VehicleAutopilotAccelCommand;
}

const DEG2RAD = Math.PI / 180;

export class VehicleGuidance {
  public readonly config: VehicleGuidanceConfig;
  private readonly navGain: number;
  private readonly tGoFreezeSec: number;
  private readonly loftPitchRad: number;
  private readonly loftExitRangeM: number;

  private frozen = false;
  private lastNormalCmdMS2 = 0;
  private lastLateralCmdMS2 = 0;

  // 预分配临时向量与输出缓冲（热路径零堆分配）
  private readonly aCmdNedTmp = createVec3();
  private readonly aCmdBodyTmp = createVec3();
  private readonly velDirNedTmp = createVec3();
  private readonly losCrossVelTmp = createVec3();
  private readonly aGravNedTmp = createVec3(0, 0, G0);
  private readonly targetAccelPerpTmp = createVec3();

  public readonly output: MutableVehicleAutopilotAccelCommand = {
    normalAccelCmdMS2: 0,
    lateralAccelCmdMS2: 0,
    rollRateCmdRadS: 0
  };

  constructor(config: VehicleGuidanceConfig) {
    this.config = config;
    this.navGain = config.navGain ?? (config.mode === 'direct_apn' ? 5.2 : 4.2);
    this.tGoFreezeSec = config.tGoFreezeSec ?? 0.08;
    this.loftPitchRad = config.loftPitchRad ?? 11.0 * DEG2RAD;
    this.loftExitRangeM = config.loftExitRangeM ?? 13800;
  }

  public reset(): void {
    this.frozen = false;
    this.lastNormalCmdMS2 = 0;
    this.lastLateralCmdMS2 = 0;
    this.output.normalAccelCmdMS2 = 0;
    this.output.lateralAccelCmdMS2 = 0;
    this.output.rollRateCmdRadS = 0;
  }

  public exportSnapshot(): VehicleGuidanceSnapshot {
    return {
      frozen: this.frozen,
      lastNormalCmdMS2: this.lastNormalCmdMS2,
      lastLateralCmdMS2: this.lastLateralCmdMS2,
      output: {
        normalAccelCmdMS2: this.output.normalAccelCmdMS2,
        lateralAccelCmdMS2: this.output.lateralAccelCmdMS2,
        rollRateCmdRadS: this.output.rollRateCmdRadS
      }
    };
  }

  public importSnapshot(snapshot: VehicleGuidanceSnapshot): void {
    this.frozen = snapshot.frozen;
    this.lastNormalCmdMS2 = snapshot.lastNormalCmdMS2;
    this.lastLateralCmdMS2 = snapshot.lastLateralCmdMS2;
    this.output.normalAccelCmdMS2 = snapshot.output.normalAccelCmdMS2;
    this.output.lateralAccelCmdMS2 = snapshot.output.lateralAccelCmdMS2;
    this.output.rollRateCmdRadS = snapshot.output.rollRateCmdRadS;
  }

  /**
   * 零堆分配原地制导计算（写入 out，默认写入 this.output）。
   */
  public computeInPlace(
    input: VehicleGuidanceInput,
    out: MutableVehicleAutopilotAccelCommand = this.output
  ): VehicleAutopilotAccelCommand {
    // 1. 发射初始安全制导禁用期内：保持零横向机动（仅补偿轻微重力或零指令稳定离开载机）
    if (!input.guidanceActive) {
      out.normalAccelCmdMS2 = 0;
      out.lateralAccelCmdMS2 = 0;
      out.rollRateCmdRadS = 0;
      return out;
    }

    const { tracker } = input;

    // 2. 末段 t_go 冻结或近距盲区：保持最后一次有效指令，防止 1/R^2 奇点发散
    if (this.frozen || tracker.blinded || (tracker.locked && tracker.tGoSec < this.tGoFreezeSec)) {
      this.frozen = true;
      out.normalAccelCmdMS2 = this.lastNormalCmdMS2;
      out.lateralAccelCmdMS2 = this.lastLateralCmdMS2;
      out.rollRateCmdRadS = 0;
      return out;
    }

    if (!tracker.locked) {
      // 暂未锁定时维持微弱 1G 平飞重力补偿
      quatRotateNedToBody(this.aCmdBodyTmp, input.selfQuat, this.aGravNedTmp);
      out.normalAccelCmdMS2 = -this.aCmdBodyTmp[2]!;
      out.lateralAccelCmdMS2 = -this.aCmdBodyTmp[1]!;
      out.rollRateCmdRadS = 0;
      return out;
    }

    const speed = Math.max(vec3Norm(input.selfVelNedMS), 1.0);
    const invSpeed = 1 / speed;
    this.velDirNedTmp[0] = input.selfVelNedMS[0]! * invSpeed;
    this.velDirNedTmp[1] = input.selfVelNedMS[1]! * invSpeed;
    this.velDirNedTmp[2] = input.selfVelNedMS[2]! * invSpeed;

    // 3. 三维增广比例导引（APN）指令加速度（NED）：
    //    a_pn = N' * Vc * (Omega_los × u_los) + 0.5 * N' * a_t_perp
    const Vc = Math.max(tracker.closingSpeedMS, 0.25 * speed);
    vec3Cross(this.losCrossVelTmp, tracker.losRateNed, tracker.losUnitNed);

    this.aCmdNedTmp[0] = this.navGain * Vc * this.losCrossVelTmp[0]!;
    this.aCmdNedTmp[1] = this.navGain * Vc * this.losCrossVelTmp[1]!;
    this.aCmdNedTmp[2] = this.navGain * Vc * this.losCrossVelTmp[2]!;

    // 若存在目标机动加速度估计，叠加 APN 增广项 (N'/2) * a_t_perp
    if (input.targetAccelEstNedMS2) {
      const dotL = vec3Dot(input.targetAccelEstNedMS2, tracker.losUnitNed);
      this.targetAccelPerpTmp[0] = input.targetAccelEstNedMS2[0]! - dotL * tracker.losUnitNed[0]!;
      this.targetAccelPerpTmp[1] = input.targetAccelEstNedMS2[1]! - dotL * tracker.losUnitNed[1]!;
      this.targetAccelPerpTmp[2] = input.targetAccelEstNedMS2[2]! - dotL * tracker.losUnitNed[2]!;
      const halfN = 0.5 * this.navGain;
      this.aCmdNedTmp[0] = this.aCmdNedTmp[0]! + halfN * this.targetAccelPerpTmp[0]!;
      this.aCmdNedTmp[1] = this.aCmdNedTmp[1]! + halfN * this.targetAccelPerpTmp[1]!;
      this.aCmdNedTmp[2] = this.aCmdNedTmp[2]! + halfN * this.targetAccelPerpTmp[2]!;
    }

    // 重力前馈补偿（NED 中重力为 +G0 向下，需施加 -G0 向上加速度抵消弹道下坠）
    this.aCmdNedTmp[2] = this.aCmdNedTmp[2]! - G0;

    // 4. 中段高抛偏置（仅 loft_then_apn 模式，在中段高空段主动抬头爬升降低大气阻力）
    if (this.config.mode === 'loft_then_apn') {
      const altM = -input.selfPosNedM[2]!;
      const inLoftPhase =
        tracker.rangeM > this.loftExitRangeM &&
        input.timeSinceLaunchSec < 5.2 &&
        altM < 5950;

      if (inLoftPhase) {
        // 当前弹道倾角 gamma = asin(-v_D / V)
        const gammaRad = Math.asin(clampValue(-this.velDirNedTmp[2]!, -1, 1));
        const gammaErr = this.loftPitchRad - gammaRad;
        // 叠加平滑向上高抛偏置加速度（NED 负 Z 向上）
        const loftUpAccel = clampValue(gammaErr * 200, -1.5 * G0, 5.0 * G0);
        // 水平面继续保持 APN 对准目标，垂直面由高抛偏置主导能量管理
        this.aCmdNedTmp[2] = -(loftUpAccel + G0);
      }
    }

    // 5. 转换至 FRD 机体系，提取法向 (-Z 向上) 与侧向 (+Y 向右) 过载指令并按 maxAccelG 圆限幅
    quatRotateNedToBody(this.aCmdBodyTmp, input.selfQuat, this.aCmdNedTmp);

    let ayCmd = this.aCmdBodyTmp[1]!;
    let azCmd = this.aCmdBodyTmp[2]!;
    const maxA = this.config.maxAccelG * G0;
    const normLat = Math.hypot(ayCmd, azCmd);
    if (normLat > maxA && normLat > 1e-9) {
      const s = maxA / normLat;
      ayCmd *= s;
      azCmd *= s;
    }

    this.lastLateralCmdMS2 = ayCmd;
    this.lastNormalCmdMS2 = azCmd;

    out.normalAccelCmdMS2 = azCmd;
    out.lateralAccelCmdMS2 = ayCmd;
    out.rollRateCmdRadS = 0;
    return out;
  }

  public compute(input: VehicleGuidanceInput): VehicleAutopilotAccelCommand {
    return this.computeInPlace(input, this.output);
  }
}
