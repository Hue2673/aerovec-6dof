/**
 * 刚性门禁与起落架/作动器配置 Zod 校验模块。
 *
 * 硬性规范（实施计划 4.4.4 节）：
 * 1. 进入显式 RK4 的连续一阶作动器必须满足 tau >= 4 * dt；
 *    若 tau < 4 * dt，必须显式启用解析指数离散模式（或由校验门禁拒绝进入连续 RK4）。
 * 2. 松弛长度轮胎必须满足 V_max * dt_sub / L < 2（纵向 Lx 与侧向 Ly 均严格满足），
 *    以保证固定子步长显式积分稳定性。
 */

import { z } from 'zod';

export const vec3TupleSchema = z.tuple([
  z.number().finite(),
  z.number().finite(),
  z.number().finite()
]);

export interface ActuatorStiffnessCheckResult {
  readonly ok: boolean;
  readonly ratio: number;
  readonly requiredMinTauSec: number;
  readonly mode: 'continuous_rk4' | 'discrete_exact';
  readonly message?: string;
}

/**
 * 检查单个一阶作动器的显式 RK4 刚性门禁：tau >= 4 * dt。
 */
export function checkActuatorStiffnessGate(
  tauSec: number,
  dtSec: number
): ActuatorStiffnessCheckResult {
  if (!Number.isFinite(dtSec) || dtSec <= 0) {
    return {
      ok: false,
      ratio: 0,
      requiredMinTauSec: Number.POSITIVE_INFINITY,
      mode: 'discrete_exact',
      message: `Invalid integration step dtSec=${dtSec}`
    };
  }
  const requiredMinTauSec = 4 * dtSec;
  if (!Number.isFinite(tauSec) || tauSec < 0) {
    return {
      ok: false,
      ratio: 0,
      requiredMinTauSec,
      mode: 'discrete_exact',
      message: `Invalid actuator time constant tauSec=${tauSec}`
    };
  }
  const ratio = tauSec / dtSec;
  if (tauSec >= requiredMinTauSec) {
    return {
      ok: true,
      ratio,
      requiredMinTauSec,
      mode: 'continuous_rk4'
    };
  }
  return {
    ok: false,
    ratio,
    requiredMinTauSec,
    mode: 'discrete_exact',
    message: `Actuator tau=${tauSec}s violates continuous RK4 gate tau >= 4*dt (${requiredMinTauSec}s); must use exact discrete exponential update`
  };
}

export interface TireRelaxationStiffnessResult {
  readonly ok: boolean;
  readonly longitudinalCourant: number;
  readonly lateralCourant: number;
  readonly maxCourant: number;
  readonly limit: number;
  readonly message?: string;
}

/**
 * 检查松弛长度轮胎的显式子步刚性门禁：V_max * dt_sub / L < 2。
 */
export function checkTireRelaxationStiffnessGate(
  maxGroundSpeedMs: number,
  dtSubSec: number,
  relaxationLengthLongM: number,
  relaxationLengthLatM: number
): TireRelaxationStiffnessResult {
  const limit = 2.0;
  if (
    !Number.isFinite(maxGroundSpeedMs) ||
    maxGroundSpeedMs <= 0 ||
    !Number.isFinite(dtSubSec) ||
    dtSubSec <= 0 ||
    !Number.isFinite(relaxationLengthLongM) ||
    relaxationLengthLongM <= 0 ||
    !Number.isFinite(relaxationLengthLatM) ||
    relaxationLengthLatM <= 0
  ) {
    return {
      ok: false,
      longitudinalCourant: Number.POSITIVE_INFINITY,
      lateralCourant: Number.POSITIVE_INFINITY,
      maxCourant: Number.POSITIVE_INFINITY,
      limit,
      message: 'Tire stiffness gate parameters must all be finite positive numbers'
    };
  }

  const longitudinalCourant = (maxGroundSpeedMs * dtSubSec) / relaxationLengthLongM;
  const lateralCourant = (maxGroundSpeedMs * dtSubSec) / relaxationLengthLatM;
  const maxCourant = Math.max(longitudinalCourant, lateralCourant);
  const ok = maxCourant < limit;

  return {
    ok,
    longitudinalCourant,
    lateralCourant,
    maxCourant,
    limit,
    message: ok
      ? undefined
      : `Tire relaxation stiffness gate violated: V_max*dt_sub/L = ${maxCourant.toFixed(6)} >= ${limit} (long=${longitudinalCourant.toFixed(6)}, lat=${lateralCourant.toFixed(6)})`
  };
}

/**
 * 创建带显式步长刚性门禁（tau >= 4 * dt）的作动器 Zod Schema。
 * 当 allowDiscreteFallback = false（严格连续作动器）时，tau < 4 * dt 直接校验失败。
 */
export function createActuatorSpecSchema(dtSec: number, allowDiscreteFallback = false) {
  return z
    .object({
      minPos: z.number().finite(),
      maxPos: z.number().finite(),
      maxRate: z.number().finite().positive(),
      tauSec: z.number().finite().nonnegative()
    })
    .superRefine((val, ctx) => {
      if (val.minPos > val.maxPos) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['minPos'],
          message: `minPos (${val.minPos}) must be <= maxPos (${val.maxPos})`
        });
      }
      if (!allowDiscreteFallback) {
        const gate = checkActuatorStiffnessGate(val.tauSec, dtSec);
        if (!gate.ok) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['tauSec'],
            message: gate.message ?? 'Actuator stiffness gate failed'
          });
        }
      }
    });
}

/**
 * 单个轮胎与松弛长度/刷毛静摩擦配置 Zod Schema。
 */
export const tireConfigSchema = z
  .object({
    /** 纵向松弛长度 L_x (m) */
    relaxationLengthLongM: z.number().finite().positive(),
    /** 侧向松弛长度 L_y (m) */
    relaxationLengthLatM: z.number().finite().positive(),
    /** 滚动阻力系数 mu_roll */
    rollingFrictionCoeff: z.number().finite().nonnegative().max(0.5),
    /** 最大纵向制动摩擦系数 mu_brake */
    brakeFrictionCoeff: z.number().finite().positive().max(2.5),
    /** 最大侧向抓地摩擦系数 mu_lat */
    lateralFrictionCoeff: z.number().finite().positive().max(2.5),
    /** 归一化侧偏刚度 C_alpha / F_N (1/rad)，典型航空轮胎 4 ~ 12 */
    corneringStiffnessPerLoad: z.number().finite().positive().default(7.5),
    /** 纵向松弛力饱和增益 */
    longitudinalSlipGain: z.number().finite().positive().default(3.0),
    /** 低速刷毛静摩擦刚度 k_b (N/m) */
    bristleStiffnessNPerM: z.number().finite().positive(),
    /** 低速刷毛阻尼 c_b (N*s/m) */
    bristleDampingNsPerM: z.number().finite().nonnegative(),
    /** 低速纯耗散过渡特征速度 v_trans (m/s)，控制停驻阻尼极点 */
    lowSpeedTransitionMs: z.number().finite().positive().default(0.05),
    /** 低速刷毛粘滞捕捉速度阈值 v_stick (m/s) */
    bristleEngageSpeedMs: z.number().finite().positive().default(0.015),
    /** 离地状态衰减时间常数 (s) */
    airborneDecayTauSec: z.number().finite().positive().default(0.05)
  })
  .superRefine((val, ctx) => {
    if (val.brakeFrictionCoeff < val.rollingFrictionCoeff) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['brakeFrictionCoeff'],
        message: 'brakeFrictionCoeff must be >= rollingFrictionCoeff'
      });
    }
  });

/**
 * 单条油气起落架支柱配置 Zod Schema。
 */
export const gearStrutConfigSchema = z
  .object({
    id: z.string().min(1),
    /** 支柱上铰点在结构基准 FRD 中的坐标 (m) */
    attachPointM: vec3TupleSchema,
    /** 支柱伸展方向单位矢量（结构基准 FRD，默认向下 [0, 0, 1]） */
    strutAxisBody: vec3TupleSchema.default([0, 0, 1]),
    /** 未压缩时从上铰点至轮胎触地底缘的总长度 L_0 (m) */
    uncompressedLengthM: z.number().finite().positive(),
    /** 允许的最大压缩行程 s_max (m) */
    maxStrokeM: z.number().finite().positive(),
    /** 油气预紧力 F_pre (N) */
    preloadN: z.number().finite().nonnegative().default(0),
    /** 线性弹簧刚度 k_1 (N/m) */
    springStiffnessNPerM: z.number().finite().positive(),
    /** 二次非线性刚度 k_2 (N/m^2) */
    springQuadraticNPerM2: z.number().finite().nonnegative().default(0),
    /** 气室压缩比参数 beta_g in [0, 0.85)，0 表示不启用多方气室附加项 */
    gasCompressionRatio: z.number().finite().min(0).max(0.85).default(0),
    /** 气室多方指数 gamma（绝热/多方压缩典型 1.1~1.3） */
    gasPolytropicIndex: z.number().finite().min(1.0).max(1.6).default(1.2),
    /** 气室参考基准力 F_gas0 (N) */
    gasReferenceForceN: z.number().finite().nonnegative().default(0),
    /** 压缩线性阻尼 c_comp (N*s/m) */
    compressionDampingNsPerM: z.number().finite().nonnegative(),
    /** 压缩二次液压节流阻尼 c_comp2 (N*s^2/m^2) */
    compressionQuadraticDampingNs2PerM2: z.number().finite().nonnegative().default(0),
    /** 回弹线性阻尼 c_reb (N*s/m) */
    reboundDampingNsPerM: z.number().finite().nonnegative(),
    /** 回弹二次液压节流阻尼 c_reb2 (N*s^2/m^2) */
    reboundQuadraticDampingNs2PerM2: z.number().finite().nonnegative().default(0),
    /** 末段防撞块起始行程比（占 maxStrokeM，默认 0.88） */
    bumpStopStartRatio: z.number().finite().min(0.6).max(0.98).default(0.88),
    /** 防撞块刚度系数倍乘（相对线性刚度，默认 12） */
    bumpStopStiffnessMultiplier: z.number().finite().nonnegative().default(12),
    /** 是否支持前轮转向 */
    steerable: z.boolean().default(false),
    /** 最大转向角 (rad) */
    maxSteerAngleRad: z.number().finite().nonnegative().max(Math.PI / 2).default(0),
    /** 刹车分组：none / left / right / both */
    brakeGroup: z.enum(['none', 'left', 'right', 'both']).default('none'),
    /** 轮胎参数 */
    tire: tireConfigSchema
  })
  .superRefine((val, ctx) => {
    if (val.maxStrokeM >= val.uncompressedLengthM) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['maxStrokeM'],
        message: 'maxStrokeM must be strictly less than uncompressedLengthM'
      });
    }
    const norm = Math.hypot(
      val.strutAxisBody[0],
      val.strutAxisBody[1],
      val.strutAxisBody[2]
    );
    if (norm <= 1e-9) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['strutAxisBody'],
        message: 'strutAxisBody cannot be zero vector'
      });
    }
  });

/**
 * 完整起落架系统配置 Zod Schema（内建 V_max * dt_sub / L < 2 刚性门禁交叉校验）。
 */
export const landingGearSystemConfigSchema = z
  .object({
    /** 基础战机步长 dt_base (s)，默认 0.005 (200Hz) */
    baseStepDtSec: z.number().finite().positive().default(0.005),
    /** 接地期间整机固定子步数 N（N * 200Hz，默认 4 => 800Hz, dt_sub = 1.25ms） */
    substepsOnContact: z.number().int().min(1).max(32).default(4),
    /** 跑道地面在 NED 坐标系下的 D 坐标 (m)，默认 0（海平面海拔 0） */
    groundNedZM: z.number().finite().default(0),
    /** 轮胎设计最高接地滑跑速度 V_max (m/s)，用于校验 V_max * dt_sub / L < 2 */
    maxGroundSpeedMs: z.number().finite().positive().default(110),
    /** 200Hz 步边界预判即将触地的安全裕度 (m) */
    contactPredictMarginM: z.number().finite().nonnegative().default(0.01),
    /** 支柱列表 */
    struts: z.array(gearStrutConfigSchema).min(1)
  })
  .superRefine((val, ctx) => {
    const dtSub = val.baseStepDtSec / val.substepsOnContact;
    val.struts.forEach((strut, idx) => {
      const gate = checkTireRelaxationStiffnessGate(
        val.maxGroundSpeedMs,
        dtSub,
        strut.tire.relaxationLengthLongM,
        strut.tire.relaxationLengthLatM
      );
      if (!gate.ok) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['struts', idx, 'tire'],
          message: `[${strut.id}] ${gate.message ?? 'Tire relaxation stiffness gate failed'}`
        });
      }
      // 同时检验离地衰减时间常数非刚性：tau_air >= 4 * dt_sub
      if (strut.tire.airborneDecayTauSec < 4 * dtSub) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['struts', idx, 'tire', 'airborneDecayTauSec'],
          message: `[${strut.id}] airborneDecayTauSec (${strut.tire.airborneDecayTauSec}s) must be >= 4 * dt_sub (${4 * dtSub}s)`
        });
      }
    });
  });

export type TireConfig = z.infer<typeof tireConfigSchema>;
export type TireConfigInput = z.input<typeof tireConfigSchema>;
export type GearStrutConfig = z.infer<typeof gearStrutConfigSchema>;
export type GearStrutConfigInput = z.input<typeof gearStrutConfigSchema>;
export type LandingGearSystemConfig = z.infer<typeof landingGearSystemConfigSchema>;
export type LandingGearSystemConfigInput = z.input<typeof landingGearSystemConfigSchema>;
