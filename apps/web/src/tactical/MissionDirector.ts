import type { ScenarioId, ScenarioRuntimeMeta } from '../scenarios/scenarioCatalog.js';
import {
  T_OFF_ACTIVE,
  T_OFF_POS_D,
  T_OFF_POS_E,
  T_OFF_POS_N,
  T_OFF_VEL_D,
  T_OFF_VEL_E,
  T_OFF_VEL_N,
  TF_F_AGL,
  TF_F_AIRSPEED,
  TF_F_ALPHA,
  TF_F_FUEL,
  TF_F_FUEL_MAX,
  TF_F_GEAR_CONTACT,
  TF_F_GEAR_DEPLOYED,
  TF_F_MACH,
  TF_F_MODE,
  TF_F_NZ,
  TF_F_POS_D,
  TF_F_POS_E,
  TF_F_POS_N,
  TF_F_Q0,
  TF_F_Q1,
  TF_F_Q2,
  TF_F_Q3,
  TF_F_VEL_D,
  TF_F_VEL_E,
  TF_F_VEL_N,
  TF_TARGET_COUNT,
  TF_TARGETS_OFFSET,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_CPA_REACHED,
  V_FLAG_MOUNTED,
  V_OFF_BEST_CPA,
  V_OFF_FLAGS,
  VEHICLE_BLOCK_STRIDE,
  modeFromCode
} from '../worker/simProtocol.js';

const RAD2DEG = 180 / Math.PI;

export type MissionGrade = 'ACTIVE' | 'S' | 'A' | 'B' | 'C';
export type WarningLevel = 'none' | 'caution' | 'warning';

export interface TacticalTargetScreen {
  /** 是否存在激活目标 */
  active: boolean;
  /** 目标是否位于相机前方（可用于屏幕 TD Box 叠加） */
  inFront: boolean;
  /** 是否处于当前视口画幅内 */
  onScreen: boolean;
  /** 归一化屏幕坐标 [0, 1]（超出视口时钳位至边缘以供指向箭绘制） */
  screenXNorm: number;
  screenYNorm: number;
  /** 离轴角（deg），用于计算视场外边缘指向箭头方向 */
  edgeAngleRad: number;
}

export interface TacticalState {
  scenarioId: ScenarioId;
  hasTarget: boolean;
  targetRangeM: number;
  closureRateMS: number;
  boresightDeg: number;
  /** 动态发射区 DLZ 参数（单位 m） */
  rMinM: number;
  rNeM: number;
  rMaxM: number;
  /** 0 = Rmin，1 = Rmax */
  dlzRatio: number;
  inRange: boolean;
  inNoEscapeZone: boolean;
  shootCue: boolean;
  remainingVehicles: number;
  bestCpaM: number;
  cpaHitCount: number;

  /** 机载主告警状态 */
  pullUp: boolean;
  overG: boolean;
  aoaLimit: boolean;
  lowFuel: boolean;
  warningLevel: WarningLevel;
  warningText: string;

  /** 战术科目进度与评分 */
  missionTitle: string;
  missionHint: string;
  missionProgress: number; // [0, 1]
  missionCompleted: boolean;
  missionGrade: MissionGrade;
  missionScore: number;

  /** 由 FlightScene 零分配回填的 3D->2D 目标投影结果 */
  readonly screenTarget: TacticalTargetScreen;
}

interface MissionSpec {
  readonly title: string;
  readonly hint: string;
  readonly rMinM: number;
  readonly rNeM: number;
  readonly rMaxM: number;
}

const MISSION_SPECS: Readonly<Record<ScenarioId, MissionSpec>> = {
  f16_combat_cruise: {
    title: '近距截击',
    hint: '切入 DLZ 发射近距弹命中靶机 (CPA ≤ 25m)',
    rMinM: 450,
    rNeM: 3200,
    rMaxM: 7200
  },
  f16_runway_takeoff: {
    title: '跑道起飞',
    hint: '推满油门滑跑离地，爬升至 180m 并收起落架',
    rMinM: 500,
    rNeM: 3000,
    rMaxM: 7000
  },
  f16_supersonic_dash: {
    title: '超声速冲刺',
    hint: '开启加力保持 Mach ≥ 1.25 持续 3.0 秒',
    rMinM: 600,
    rNeM: 4200,
    rMaxM: 8800
  },
  fa18_harv_poststall: {
    title: '眼镜蛇过失速',
    hint: '大迎角突破 α ≥ 60° 并平稳改出至 α ≤ 18°',
    rMinM: 400,
    rNeM: 2400,
    rMaxM: 5000
  },
  su35_canted_tvc: {
    title: '中距高抛拦截',
    hint: '发射 MR-Glide 中距弹实现远距截获 (CPA ≤ 30m)',
    rMinM: 1800,
    rNeM: 12000,
    rMaxM: 22000
  }
};

export function createInitialTacticalState(scenarioId: ScenarioId = 'f16_combat_cruise'): TacticalState {
  const spec = MISSION_SPECS[scenarioId];
  return {
    scenarioId,
    hasTarget: false,
    targetRangeM: -1,
    closureRateMS: 0,
    boresightDeg: 180,
    rMinM: spec.rMinM,
    rNeM: spec.rNeM,
    rMaxM: spec.rMaxM,
    dlzRatio: 0,
    inRange: false,
    inNoEscapeZone: false,
    shootCue: false,
    remainingVehicles: 0,
    bestCpaM: -1,
    cpaHitCount: 0,
    pullUp: false,
    overG: false,
    aoaLimit: false,
    lowFuel: false,
    warningLevel: 'none',
    warningText: '',
    missionTitle: spec.title,
    missionHint: spec.hint,
    missionProgress: 0,
    missionCompleted: false,
    missionGrade: 'ACTIVE',
    missionScore: 0,
    screenTarget: {
      active: false,
      inFront: false,
      onScreen: false,
      screenXNorm: 0.5,
      screenYNorm: 0.5,
      edgeAngleRad: 0
    }
  };
}

/**
 * 零 GC 机载战术火控与科目考评器：
 * - 每帧直接从 Float64 遥测帧计算目标斜距、接近率、离轴角、DLZ 动态发射区与机载主告警；
 * - 针对 5 大场景实时追踪硬核科目达成度并输出 S/A/B/C 等级，全程零堆对象分配。
 */
export class MissionDirector {
  public readonly state: TacticalState;
  private lastSimTimeSec = -1;
  private wasOnGround = false;
  private liftedOff = false;
  private supersonicHoldSec = 0;
  private postStallPeaked = false;
  private peakAlphaDeg = 0;

  constructor(initialScenario: ScenarioId = 'f16_combat_cruise') {
    this.state = createInitialTacticalState(initialScenario);
  }

  public reset(scenarioId: ScenarioId): void {
    const spec = MISSION_SPECS[scenarioId] ?? MISSION_SPECS.f16_combat_cruise;
    const s = this.state;
    s.scenarioId = scenarioId;
    s.hasTarget = false;
    s.targetRangeM = -1;
    s.closureRateMS = 0;
    s.boresightDeg = 180;
    s.rMinM = spec.rMinM;
    s.rNeM = spec.rNeM;
    s.rMaxM = spec.rMaxM;
    s.dlzRatio = 0;
    s.inRange = false;
    s.inNoEscapeZone = false;
    s.shootCue = false;
    s.remainingVehicles = 0;
    s.bestCpaM = -1;
    s.cpaHitCount = 0;
    s.pullUp = false;
    s.overG = false;
    s.aoaLimit = false;
    s.lowFuel = false;
    s.warningLevel = 'none';
    s.warningText = '';
    s.missionTitle = spec.title;
    s.missionHint = spec.hint;
    s.missionProgress = 0;
    s.missionCompleted = false;
    s.missionGrade = 'ACTIVE';
    s.missionScore = 0;
    s.screenTarget.active = false;
    s.screenTarget.inFront = false;
    s.screenTarget.onScreen = false;

    this.lastSimTimeSec = -1;
    this.wasOnGround = scenarioId === 'f16_runway_takeoff';
    this.liftedOff = false;
    this.supersonicHoldSec = 0;
    this.postStallPeaked = false;
    this.peakAlphaDeg = 0;
  }

  public update(frame: Float64Array, meta: ScenarioRuntimeMeta | null): TacticalState {
    const s = this.state;
    const scenarioId = meta?.scenarioId ?? s.scenarioId;
    if (scenarioId !== s.scenarioId) {
      this.reset(scenarioId);
    }

    const tSec = frame[TF_TIME_SEC]!;
    if (tSec < this.lastSimTimeSec - 0.5) {
      this.reset(scenarioId);
    }
    const dtSec = this.lastSimTimeSec >= 0 ? Math.max(0, Math.min(0.25, tSec - this.lastSimTimeSec)) : 0;
    this.lastSimTimeSec = tSec;

    // 1. 武器挂载与脱靶量（CPA）统计
    const vCount = Math.round(frame[TF_VEHICLE_COUNT]!);
    let mounted = 0;
    let bestCpa = Infinity;
    let cpaHits = 0;
    for (let i = 0; i < vCount; i++) {
      const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
      const flags = Math.round(frame[base + V_OFF_FLAGS]!);
      if ((flags & V_FLAG_MOUNTED) !== 0) {
        mounted++;
      } else if ((flags & V_FLAG_CPA_REACHED) !== 0) {
        const cpa = frame[base + V_OFF_BEST_CPA]!;
        if (cpa >= 0 && cpa < bestCpa) bestCpa = cpa;
        if (cpa >= 0 && cpa <= 30) cpaHits++;
      }
    }
    s.remainingVehicles = mounted;
    s.bestCpaM = Number.isFinite(bestCpa) ? bestCpa : -1;
    s.cpaHitCount = cpaHits;

    // 2. 目标相对几何、离轴角与 DLZ 动态发射区解算
    const tCount = Math.round(frame[TF_TARGET_COUNT]!);
    const tBase = TF_TARGETS_OFFSET;
    if (tCount > 0 && frame[tBase + T_OFF_ACTIVE]! > 0.5) {
      const dn = frame[tBase + T_OFF_POS_N]! - frame[TF_F_POS_N]!;
      const de = frame[tBase + T_OFF_POS_E]! - frame[TF_F_POS_E]!;
      const dd = frame[tBase + T_OFF_POS_D]! - frame[TF_F_POS_D]!;
      const range = Math.hypot(dn, de, dd);
      s.hasTarget = true;
      s.targetRangeM = range;

      if (range > 1e-3) {
        const invR = 1 / range;
        const losN = dn * invR;
        const losE = de * invR;
        const losD = dd * invR;

        // 接近率 Vc = -(v_target - v_fighter) · LOS（正值代表正在接近目标）
        const rvn = frame[tBase + T_OFF_VEL_N]! - frame[TF_F_VEL_N]!;
        const rve = frame[tBase + T_OFF_VEL_E]! - frame[TF_F_VEL_E]!;
        const rvd = frame[tBase + T_OFF_VEL_D]! - frame[TF_F_VEL_D]!;
        s.closureRateMS = -(rvn * losN + rve * losE + rvd * losD);

        // 机头前向单位矢量（FRD [1,0,0] 经四元数 q=[q0,q1,q2,q3] 旋至 NED）
        const q0 = frame[TF_F_Q0]!;
        const q1 = frame[TF_F_Q1]!;
        const q2 = frame[TF_F_Q2]!;
        const q3 = frame[TF_F_Q3]!;
        const noseN = 1 - 2 * (q2 * q2 + q3 * q3);
        const noseE = 2 * (q1 * q2 + q0 * q3);
        const noseD = 2 * (q1 * q3 - q0 * q2);
        const cosOff = Math.max(-1, Math.min(1, noseN * losN + noseE * losE + noseD * losD));
        s.boresightDeg = Math.acos(cosOff) * RAD2DEG;
      } else {
        s.closureRateMS = 0;
        s.boresightDeg = 0;
      }

      // 动态发射区随载机马赫数与高度微调（更贴近真实能量包线）
      const spec = MISSION_SPECS[scenarioId] ?? MISSION_SPECS.f16_combat_cruise;
      const machBoost = 1 + Math.max(-0.2, Math.min(0.45, (frame[TF_F_MACH]! - 0.5) * 0.55));
      s.rMinM = spec.rMinM;
      s.rNeM = spec.rNeM * machBoost;
      s.rMaxM = spec.rMaxM * machBoost;
      const span = Math.max(100, s.rMaxM - s.rMinM);
      s.dlzRatio = Math.max(0, Math.min(1, (range - s.rMinM) / span));
      s.inRange = range >= s.rMinM && range <= s.rMaxM;
      s.inNoEscapeZone = range >= s.rMinM && range <= s.rNeM;
      s.shootCue = s.remainingVehicles > 0 && s.inRange && s.boresightDeg <= 22;
    } else {
      s.hasTarget = false;
      s.targetRangeM = -1;
      s.closureRateMS = 0;
      s.boresightDeg = 180;
      s.dlzRatio = 0;
      s.inRange = false;
      s.inNoEscapeZone = false;
      s.shootCue = false;
    }

    // 3. 机载主告警解算（GPWS PULL UP / OVER-G / AOA LIMIT / LOW FUEL）
    const aglM = frame[TF_F_AGL]!;
    const vsiMS = -frame[TF_F_VEL_D]!;
    const gearDn = frame[TF_F_GEAR_DEPLOYED]! > 0.5;
    const wow = Math.round(frame[TF_F_GEAR_CONTACT]!) > 0;
    const alphaDeg = frame[TF_F_ALPHA]! * RAD2DEG;
    const alphaAbs = Math.abs(alphaDeg);
    const nzAbs = Math.abs(frame[TF_F_NZ]!);
    const mode = modeFromCode(frame[TF_F_MODE]!);
    const fuelFrac = frame[TF_F_FUEL]! / Math.max(1, frame[TF_F_FUEL_MAX]!);

    s.pullUp = !wow && ((aglM < 180 && vsiMS < -14) || (aglM < 65 && !gearDn && vsiMS < -2));
    s.overG = nzAbs > 7.8;
    s.aoaLimit = mode === 'post_stall' ? alphaAbs > 76 : alphaAbs > 26;
    s.lowFuel = fuelFrac < 0.15;

    if (s.pullUp) {
      s.warningLevel = 'warning';
      s.warningText = 'PULL UP';
    } else if (s.overG) {
      s.warningLevel = 'warning';
      s.warningText = 'OVER-G';
    } else if (s.aoaLimit) {
      s.warningLevel = 'caution';
      s.warningText = 'AOA LIMIT';
    } else if (s.lowFuel) {
      s.warningLevel = 'caution';
      s.warningText = 'BINGO FUEL';
    } else {
      s.warningLevel = 'none';
      s.warningText = '';
    }

    // 4. 分场景战术科目考评
    this.evaluateMission(frame, dtSec, aglM, gearDn, wow, alphaDeg);
    return s;
  }

  private evaluateMission(
    frame: Float64Array,
    dtSec: number,
    aglM: number,
    gearDn: boolean,
    wow: boolean,
    alphaDeg: number
  ): void {
    const s = this.state;
    const mach = frame[TF_F_MACH]!;
    const airspeed = frame[TF_F_AIRSPEED]!;

    switch (s.scenarioId) {
      case 'f16_combat_cruise': {
        if (s.bestCpaM >= 0) {
          const hit = s.bestCpaM <= 25;
          s.missionProgress = hit ? 1 : Math.min(0.85, 25 / Math.max(25, s.bestCpaM));
          if (hit) {
            s.missionCompleted = true;
            if (s.bestCpaM <= 8) {
              s.missionGrade = 'S';
              s.missionScore = 100;
            } else if (s.bestCpaM <= 16) {
              s.missionGrade = 'A';
              s.missionScore = 90;
            } else {
              s.missionGrade = 'B';
              s.missionScore = 80;
            }
            s.missionHint = `实弹截获成功 · 脱靶量 ${s.bestCpaM.toFixed(1)} m`;
          } else {
            s.missionHint = `实弹最近脱靶 ${s.bestCpaM.toFixed(1)} m（目标 ≤ 25m）`;
          }
        } else if (s.shootCue) {
          s.missionProgress = 0.55;
          s.missionHint = 'SHOOT CUE · 进入有效射程，按 Space / 发射';
        } else {
          s.missionProgress = s.inRange ? 0.35 : 0.12;
        }
        break;
      }

      case 'f16_runway_takeoff': {
        if (wow) this.wasOnGround = true;
        if (this.wasOnGround && !wow && aglM > 4) {
          this.liftedOff = true;
        }
        if (!this.liftedOff) {
          s.missionProgress = Math.min(0.45, (airspeed / 85) * 0.45);
          s.missionHint = airspeed < 60 ? '推满油门滑跑加速 (目标抬轮 ≥ 75 m/s)' : '达到抬轮空速，柔和拉杆离地';
        } else {
          const altProg = Math.min(1, aglM / 180);
          s.missionProgress = 0.45 + altProg * (gearDn ? 0.4 : 0.55);
          if (aglM >= 180 && !gearDn) {
            s.missionCompleted = true;
            s.missionGrade = airspeed >= 110 ? 'S' : 'A';
            s.missionScore = airspeed >= 110 ? 98 : 88;
            s.missionHint = `起飞爬升完成 · AGL ${Math.round(aglM)}m / 起落架已收`;
          } else if (aglM >= 45 && gearDn) {
            s.missionHint = `已离地 ${Math.round(aglM)}m · 按 G 收起落架并爬升至 180m`;
          } else {
            s.missionHint = `正爬升 AGL ${Math.round(aglM)}m / 180m`;
          }
        }
        break;
      }

      case 'f16_supersonic_dash': {
        if (mach >= 1.25) {
          this.supersonicHoldSec += dtSec;
        } else {
          this.supersonicHoldSec = Math.max(0, this.supersonicHoldSec - dtSec * 0.5);
        }
        const holdFrac = Math.min(1, this.supersonicHoldSec / 3.0);
        s.missionProgress = Math.max(s.missionProgress, holdFrac);
        if (this.supersonicHoldSec >= 3.0) {
          s.missionCompleted = true;
          s.missionGrade = mach >= 1.45 ? 'S' : 'A';
          s.missionScore = mach >= 1.45 ? 100 : 90;
          s.missionHint = `超声速冲刺达成 · 当前 M${mach.toFixed(2)}`;
        } else if (mach >= 1.25) {
          s.missionHint = `保持 M${mach.toFixed(2)} 中… (${this.supersonicHoldSec.toFixed(1)}/3.0s)`;
        } else {
          s.missionHint = `推满加力突破 M1.25（当前 M${mach.toFixed(2)}）`;
        }
        break;
      }

      case 'fa18_harv_poststall': {
        if (alphaDeg > this.peakAlphaDeg) this.peakAlphaDeg = alphaDeg;
        if (alphaDeg >= 60) this.postStallPeaked = true;

        if (!this.postStallPeaked) {
          s.missionProgress = Math.min(0.6, Math.max(0, alphaDeg / 60) * 0.6);
          s.missionHint = `满拉俯仰进入大迎角（峰值 ${this.peakAlphaDeg.toFixed(0)}° / 60°）`;
        } else if (alphaDeg <= 18 && airspeed >= 65) {
          s.missionProgress = 1;
          s.missionCompleted = true;
          s.missionGrade = this.peakAlphaDeg >= 70 ? 'S' : 'A';
          s.missionScore = this.peakAlphaDeg >= 70 ? 100 : 90;
          s.missionHint = `眼镜蛇改出完成 · 峰值 α ${this.peakAlphaDeg.toFixed(1)}°`;
        } else {
          s.missionProgress = 0.78;
          s.missionHint = `已达 α ${this.peakAlphaDeg.toFixed(0)}°！松杆推油门改出至 α ≤ 18°`;
        }
        break;
      }

      case 'su35_canted_tvc': {
        if (s.bestCpaM >= 0) {
          const hit = s.bestCpaM <= 30;
          s.missionProgress = hit ? 1 : Math.min(0.85, 30 / Math.max(30, s.bestCpaM));
          if (hit) {
            s.missionCompleted = true;
            s.missionGrade = s.bestCpaM <= 10 ? 'S' : s.bestCpaM <= 20 ? 'A' : 'B';
            s.missionScore = s.bestCpaM <= 10 ? 100 : s.bestCpaM <= 20 ? 92 : 82;
            s.missionHint = `中距高抛命中 · CPA ${s.bestCpaM.toFixed(1)} m`;
          } else {
            s.missionHint = `中距弹最近 CPA ${s.bestCpaM.toFixed(1)} m（目标 ≤ 30m）`;
          }
        } else if (s.shootCue) {
          s.missionProgress = 0.5;
          s.missionHint = `进入中距高抛射程 (${(s.targetRangeM / 1000).toFixed(1)}km)，按 Space / 发射`;
        } else {
          s.missionProgress = s.inRange ? 0.35 : 0.12;
        }
        break;
      }
    }
  }
}
