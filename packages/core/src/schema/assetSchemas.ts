/**
 * AeroVec-6DOF 完整模块化 JSON 资产 Zod 强类型 Schema（实施计划第 5 节全字段对齐）。
 *
 * 强制红线校验：
 * 1. 全资产强制 units === "SI"、固定 signConventions、逐表标注 fidelity 与 provenance；
 * 2. 气动表强制 extrapolation === "fallback"，网格严格递增，数组长度与各轴乘积严格匹配，
 *    过渡带宽度严格小于有效域半宽（确保存在核心区且位于表有效域内侧末端）；
 * 3. 起落架复用 landingGearSystemConfigSchema（强制 V_max * dt_sub / L < 2）；
 * 4. 连续作动器校验 tau >= 4 * dt（或显式标注允许解析指数离散更新）；
 * 5. 细长体验证弹强制校验 caPowerOff(M) >= caPowerOn(M)（停车底阻不低于工作状态）。
 */

import { z } from 'zod';
import {
  checkActuatorStiffnessGate,
  landingGearSystemConfigSchema,
  vec3TupleSchema
} from './stiffnessGates.js';

export const fidelityTagSchema = z.enum([
  'wind_tunnel',
  'synthetic_extension',
  'parametric_open',
  'illustrative',
  'placeholder'
]);

export const aeroAxesSchema = z.enum(['body', 'stability', 'wind']);

/**
 * 平台强制统一舵面与力矩符号约定（任何资产均不可违背）。
 */
export const signConventionsSchema = z.object({
  deltaE: z.literal('trailing_edge_down_positive_negative_Cm'),
  deltaA: z.literal('right_aileron_trailing_edge_up_positive_positive_Cl'),
  deltaR: z.literal('trailing_edge_left_positive_negative_Cn'),
  moments: z.literal('FRD_right_hand_rule')
});

export const provenanceSchema = z.object({
  sourceTitle: z.string().min(1),
  sourceUrl: z.string().min(1),
  license: z.string().min(1),
  sourceSha256: z.string().min(1),
  transcriptionMethod: z.string().min(1),
  notes: z.string().optional()
});

export const refGeometrySchema = z.object({
  S: z.number().finite().positive(),
  b: z.number().finite().positive(),
  cbar: z.number().finite().positive(),
  d: z.number().finite().positive().optional()
});

export const strictIncreasingGridSchema = z
  .array(z.number().finite())
  .min(2)
  .superRefine((grid, ctx) => {
    for (let i = 1; i < grid.length; i++) {
      if (!(grid[i]! > grid[i - 1]!)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: [i],
          message: `Grid must be strictly increasing at index ${i}: ${grid[i - 1]} -> ${grid[i]}`
        });
        break;
      }
    }
  });

export const tableAxisJsonSchema = z.object({
  variable: z.enum(['alpha', 'beta', 'mach', 'deltaE', 'deltaA', 'deltaR', 'omegaHat']),
  grid: strictIncreasingGridSchema,
  mirrorAbs: z.boolean().optional(),
  oddSymmetry: z.boolean().optional()
});

export const ndAeroTableJsonSchema = z
  .object({
    axes: z.array(tableAxisJsonSchema).min(1).max(4),
    values: z.array(z.number().finite()).min(2),
    linearScaleVar: z
      .object({
        variable: z.enum(['deltaE', 'deltaA', 'deltaR', 'beta']),
        refValue: z.number().finite().refine((v) => Math.abs(v) > 1e-12, 'refValue cannot be 0')
      })
      .optional()
  })
  .superRefine((val, ctx) => {
    const expected = val.axes.reduce((acc, ax) => acc * ax.grid.length, 1);
    if (val.values.length !== expected) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['values'],
        message: `Table values length (${val.values.length}) does not match product of axis lengths (${expected})`
      });
    }
  });

export const rotaryDampingJsonSchema = z
  .object({
    alphaGridRad: strictIncreasingGridSchema,
    cxq: z.array(z.number().finite()).optional(),
    cyp: z.array(z.number().finite()).optional(),
    cyr: z.array(z.number().finite()).optional(),
    czq: z.array(z.number().finite()).optional(),
    clp: z.array(z.number().finite()).optional(),
    clr: z.array(z.number().finite()).optional(),
    cmq: z.array(z.number().finite()).optional(),
    cmadot: z.array(z.number().finite()).optional(),
    cmAlphaDotMergedInCmq: z.boolean().optional(),
    cnp: z.array(z.number().finite()).optional(),
    cnr: z.array(z.number().finite()).optional(),
    vMinMS: z.number().finite().positive()
  })
  .superRefine((val, ctx) => {
    const n = val.alphaGridRad.length;
    const keys = [
      'cxq',
      'cyp',
      'cyr',
      'czq',
      'clp',
      'clr',
      'cmq',
      'cmadot',
      'cnp',
      'cnr'
    ] as const;
    for (const k of keys) {
      const arr = val[k];
      if (arr && arr.length !== n) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: [k],
          message: `Damping array ${k} length (${arr.length}) must equal alphaGridRad length (${n})`
        });
      }
    }
  });

export const validityRangeSchema = z
  .object({
    mach: z.tuple([z.number().finite().nonnegative(), z.number().finite().positive()]),
    alpha: z.tuple([z.number().finite(), z.number().finite()]),
    beta: z.tuple([z.number().finite(), z.number().finite()]),
    delta: z.tuple([z.number().finite(), z.number().finite()])
  })
  .superRefine((val, ctx) => {
    if (!(val.mach[1] > val.mach[0])) {
      ctx.addIssue({ code: z.ZodIssueCode.custom, path: ['mach'], message: 'mach max must exceed min' });
    }
    if (!(val.alpha[1] > val.alpha[0])) {
      ctx.addIssue({ code: z.ZodIssueCode.custom, path: ['alpha'], message: 'alpha max must exceed min' });
    }
    if (!(val.beta[1] > val.beta[0])) {
      ctx.addIssue({ code: z.ZodIssueCode.custom, path: ['beta'], message: 'beta max must exceed min' });
    }
    if (!(val.delta[1] > val.delta[0])) {
      ctx.addIssue({ code: z.ZodIssueCode.custom, path: ['delta'], message: 'delta max must exceed min' });
    }
  });

export const transitionWidthJsonSchema = z.object({
  dAlpha: z.number().finite().nonnegative(),
  dBeta: z.number().finite().nonnegative(),
  dMach: z.number().finite().nonnegative()
});

/**
 * 独立气动数据表资产 JSON Schema（assets/aerotables/*.json）。
 */
export const aeroTableAssetSchema = z
  .object({
    schemaVersion: z.literal('1.0.0'),
    id: z.string().min(1),
    type: z.literal('aerotable'),
    units: z.literal('SI'),
    angleUnit: z.literal('rad'),
    axes: aeroAxesSchema,
    signConventions: signConventionsSchema,
    refGeometry: refGeometrySchema,
    momentRef: vec3TupleSchema,
    fidelity: fidelityTagSchema,
    provenance: provenanceSchema,
    validity: validityRangeSchema,
    transitionWidth: transitionWidthJsonSchema,
    extrapolation: z.literal('fallback'),
    c1Tables: z.array(ndAeroTableJsonSchema).min(1),
    c2Tables: z.array(ndAeroTableJsonSchema).min(1),
    c3Tables: z.array(ndAeroTableJsonSchema).min(1),
    clTables: z.array(ndAeroTableJsonSchema).min(1),
    cmTables: z.array(ndAeroTableJsonSchema).min(1),
    cnTables: z.array(ndAeroTableJsonSchema).min(1),
    damping: rotaryDampingJsonSchema,
    rotaryBalance: z
      .object({
        clTable: ndAeroTableJsonSchema.optional(),
        cmTable: ndAeroTableJsonSchema.optional(),
        cnTable: ndAeroTableJsonSchema.optional()
      })
      .optional()
  })
  .superRefine((val, ctx) => {
    const halfAlpha = 0.5 * (val.validity.alpha[1] - val.validity.alpha[0]);
    const halfBeta = 0.5 * (val.validity.beta[1] - val.validity.beta[0]);
    const halfMach = 0.5 * (val.validity.mach[1] - val.validity.mach[0]);
    if (val.transitionWidth.dAlpha >= halfAlpha) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['transitionWidth', 'dAlpha'],
        message: 'dAlpha must be strictly less than half of validity alpha span'
      });
    }
    if (val.transitionWidth.dBeta >= halfBeta) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['transitionWidth', 'dBeta'],
        message: 'dBeta must be strictly less than half of validity beta span'
      });
    }
    if (val.transitionWidth.dMach >= halfMach) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['transitionWidth', 'dMach'],
        message: 'dMach must be strictly less than half of validity mach span'
      });
    }
  });

export const table3DJsonSchema = z
  .object({
    machGrid: strictIncreasingGridSchema,
    altitudeGridM: strictIncreasingGridSchema,
    plaGrid: strictIncreasingGridSchema,
    values: z.array(z.number().finite()).min(8)
  })
  .superRefine((val, ctx) => {
    const expected = val.machGrid.length * val.altitudeGridM.length * val.plaGrid.length;
    if (val.values.length !== expected) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['values'],
        message: `Table3D values length (${val.values.length}) must equal ${expected}`
      });
    }
  });

export const table2DJsonSchema = z
  .object({
    machGrid: strictIncreasingGridSchema,
    altitudeGridM: strictIncreasingGridSchema,
    values: z.array(z.number().finite()).min(4)
  })
  .superRefine((val, ctx) => {
    const expected = val.machGrid.length * val.altitudeGridM.length;
    if (val.values.length !== expected) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['values'],
        message: `Table2D values length (${val.values.length}) must equal ${expected}`
      });
    }
  });

export const nozzleAxisJsonSchema = z
  .object({
    name: z.string().min(1).optional(),
    axis: vec3TupleSchema,
    minRad: z.number().finite(),
    maxRad: z.number().finite(),
    maxRateRadPerSec: z.number().finite().positive(),
    tauSec: z.number().finite().nonnegative()
  })
  .superRefine((val, ctx) => {
    if (val.minRad > val.maxRad) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['minRad'],
        message: 'minRad must be <= maxRad'
      });
    }
    if (Math.hypot(val.axis[0], val.axis[1], val.axis[2]) <= 1e-9) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['axis'],
        message: 'nozzle axis cannot be zero vector'
      });
    }
  });

/**
 * 涡扇发动机资产 JSON Schema（assets/engines/*.json, kind: "turbofan"）。
 */
export const turbofanEngineAssetSchema = z.object({
  schemaVersion: z.literal('1.0.0'),
  id: z.string().min(1),
  type: z.literal('engine'),
  kind: z.literal('turbofan'),
  units: z.literal('SI'),
  fidelity: fidelityTagSchema,
  provenance: provenanceSchema,
  F_gross: table3DJsonSchema,
  mdot_air: table3DJsonSchema,
  idleThrust: z.number().finite().nonnegative(),
  plaMap: z
    .object({
      throttleGrid: strictIncreasingGridSchema,
      plaValues: z.array(z.number().finite()).min(2)
    })
    .superRefine((v, ctx) => {
      if (v.throttleGrid.length !== v.plaValues.length) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['plaValues'],
          message: 'plaValues length must match throttleGrid'
        });
      }
    }),
  sfcTable: z.union([z.number().finite().positive(), table2DJsonSchema]),
  afterburner: z
    .object({
      milMaxPla: z.number().finite().positive(),
      ignitePla: z.number().finite().positive(),
      extinguishPla: z.number().finite().positive(),
      ignitionDelaySec: z.number().finite().nonnegative(),
      minSpoolForIgnition: z.number().finite().min(0).max(1),
      afterburnerFuelFlow: z.union([z.number().finite().nonnegative(), table2DJsonSchema])
    })
    .optional(),
  inletPoint: vec3TupleSchema,
  inletDistortion: z
    .object({
      alphaStartRad: z.number().finite().nonnegative(),
      alphaFullRad: z.number().finite().positive(),
      maxThrustLossFraction: z.number().finite().min(0).max(0.95),
      maxMassFlowLossFraction: z.number().finite().min(0).max(0.95).optional()
    })
    .optional(),
  spool: z.object({
    tauAccelIdleSec: z.number().finite().positive(),
    tauAccelHighSec: z.number().finite().positive(),
    tauDecelSec: z.number().finite().positive(),
    maxRatePerSec: z.number().finite().positive().optional()
  }),
  rotor: z.object({
    inertia: z.number().finite().positive(),
    maxRpm: z.number().finite().positive(),
    idleRpmRatio: z.number().finite().min(0.1).max(0.95).optional(),
    axis: vec3TupleSchema,
    spinDir: z.union([z.literal(1), z.literal(-1)])
  }),
  hingePoint: vec3TupleSchema,
  thrustLineAngles: z.object({
    pitchRad: z.number().finite(),
    yawRad: z.number().finite()
  }),
  nozzleAxes: z.array(nozzleAxisJsonSchema),
  coneLimitRad: z.number().finite().positive().optional(),
  kLoss: z.number().finite().min(0).max(0.95)
});

/**
 * 固体火箭发动机资产 JSON Schema（assets/engines/*.json, kind: "solid_rocket"）。
 */
export const solidRocketEngineAssetSchema = z
  .object({
    schemaVersion: z.literal('1.0.0'),
    id: z.string().min(1),
    type: z.literal('engine'),
    kind: z.literal('solid_rocket'),
    units: z.literal('SI'),
    fidelity: fidelityTagSchema,
    provenance: provenanceSchema,
    Ae: z.number().finite().positive(),
    nozzleExitPointM: vec3TupleSchema,
    thrustLineAngles: z
      .object({
        pitchRad: z.number().finite(),
        yawRad: z.number().finite()
      })
      .optional(),
    burnTimeSec: z.number().finite().positive(),
    initialPropellantMassKg: z.number().finite().positive(),
    timeGridSec: strictIncreasingGridSchema,
    seaLevelThrustN: z.array(z.number().finite().nonnegative()).min(2),
    massFlowRateKgS: z.array(z.number().finite().nonnegative()).min(2),
    propellantSchedule: z
      .object({
        fractionGrid: strictIncreasingGridSchema,
        cgXM: z.array(z.number().finite()).min(2),
        cgYM: z.array(z.number().finite()).min(2),
        cgZM: z.array(z.number().finite()).min(2),
        ixxKgM2: z.array(z.number().finite().nonnegative()).min(2),
        iyyKgM2: z.array(z.number().finite().nonnegative()).min(2),
        izzKgM2: z.array(z.number().finite().nonnegative()).min(2)
      })
      .optional(),
    jetVanes: z
      .object({
        id: z.string().min(1),
        intrinsicLossFraction: z.number().finite().min(0.02).max(0.05),
        nozzlePointM: vec3TupleSchema,
        zeroWhenBurnout: z.literal(true),
        vanes: z
          .array(
            z.object({
              name: z.string().min(1),
              positionM: vec3TupleSchema,
              forceAxis: vec3TupleSchema,
              liftGainK: z.number().finite().positive(),
              inducedDragGain: z.number().finite().nonnegative().optional(),
              stallAngleRad: z.number().finite().positive(),
              postStallFloorRatio: z.number().finite().min(0.1).max(1.0).optional(),
              actuator: z.object({
                minPos: z.number().finite(),
                maxPos: z.number().finite(),
                maxRate: z.number().finite().positive(),
                tauSec: z.number().finite().nonnegative()
              })
            })
          )
          .min(1)
      })
      .optional()
  })
  .superRefine((val, ctx) => {
    const n = val.timeGridSec.length;
    if (val.seaLevelThrustN.length !== n) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['seaLevelThrustN'],
        message: 'seaLevelThrustN length must match timeGridSec'
      });
    }
    if (val.massFlowRateKgS.length !== n) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['massFlowRateKgS'],
        message: 'massFlowRateKgS length must match timeGridSec'
      });
    }
  });

export const engineAssetSchema = z.union([
  turbofanEngineAssetSchema,
  solidRocketEngineAssetSchema
]);

export const inertiaTensorJsonSchema = z.object({
  ixx: z.number().finite().positive(),
  iyy: z.number().finite().positive(),
  izz: z.number().finite().positive(),
  ixy: z.number().finite().default(0),
  ixz: z.number().finite().default(0),
  iyz: z.number().finite().default(0)
});

export const fuelTankJsonSchema = z.object({
  id: z.string().min(1),
  initialMassKg: z.number().finite().nonnegative(),
  maxMassKg: z.number().finite().positive(),
  positionM: vec3TupleSchema,
  fullInertia: inertiaTensorJsonSchema,
  burnPriority: z.number().int().nonnegative(),
  emptyCutoffKg: z.number().finite().positive().default(0.05)
});

export const storeHardpointJsonSchema = z.object({
  id: z.string().min(1),
  positionM: vec3TupleSchema,
  massKg: z.number().finite().nonnegative(),
  inertia: inertiaTensorJsonSchema,
  attached: z.boolean().default(true),
  cdSubsonic: z.number().finite().nonnegative(),
  cdTransonicPeak: z.number().finite().nonnegative(),
  cdSupersonic: z.number().finite().nonnegative()
});

export const fallbackAeroJsonSchema = z.object({
  CD90: z.number().finite().positive(),
  CNmax: z.number().finite().positive(),
  cx0: z.number().finite().positive(),
  cyMax: z.number().finite().positive().optional(),
  clpSat: z.number().finite().nonpositive().optional(),
  cmqSat: z.number().finite().nonpositive().optional(),
  cnrSat: z.number().finite().nonpositive().optional(),
  vMinMS: z.number().finite().positive(),
  cpVsAlpha: z
    .array(z.tuple([z.number().finite(), z.number().finite()]))
    .min(2),
  strips: z.array(
    z.object({
      pos: vec3TupleSchema,
      chord: z.number().finite().positive(),
      span: z.number().finite().positive(),
      cla: z.number().finite().positive(),
      normalAxis: z.enum(['z', 'y'])
    })
  )
});

export const groundEffectJsonSchema = z.object({
  e: z.number().finite().positive().max(1.2),
  AR: z.number().finite().positive(),
  kDownwash: z.number().finite().nonnegative(),
  etaMin: z.number().finite().positive().max(0.5),
  alphaStallStartRad: z.number().finite().positive().optional(),
  alphaStallFullRad: z.number().finite().positive().optional()
});

export const controlSurfaceActuatorSchema = z.object({
  minPos: z.number().finite(),
  maxPos: z.number().finite(),
  maxRate: z.number().finite().positive(),
  tauSec: z.number().finite().nonnegative(),
  allowDiscreteFallback: z.boolean().default(false)
});

/**
 * 战机整机资产 JSON Schema（assets/airframes/*.json）。
 */
export const airframeAssetSchema = z
  .object({
    schemaVersion: z.literal('1.0.0'),
    id: z.string().min(1),
    name: z.string().min(1),
    type: z.literal('airframe'),
    units: z.literal('SI'),
    angleUnit: z.literal('rad'),
    axes: aeroAxesSchema,
    signConventions: signConventionsSchema,
    fidelity: fidelityTagSchema,
    provenance: provenanceSchema,
    integrationDtSec: z.number().finite().positive().default(0.005),
    refGeometry: refGeometrySchema,
    momentRef: vec3TupleSchema,
    airframeMass: z.object({
      id: z.string().min(1),
      massKg: z.number().finite().positive(),
      positionM: vec3TupleSchema,
      inertia: inertiaTensorJsonSchema
    }),
    fuelTanks: z.array(fuelTankJsonSchema).min(1),
    hardpoints: z.array(storeHardpointJsonSchema).default([]),
    aeroTableRefs: z.object({
      primary: z.string().min(1),
      supersonicExtension: z.string().min(1).optional()
    }),
    fallback: fallbackAeroJsonSchema,
    groundEffect: groundEffectJsonSchema,
    actuators: z.object({
      elevator: controlSurfaceActuatorSchema,
      aileron: controlSurfaceActuatorSchema,
      rudder: controlSurfaceActuatorSchema
    }),
    engines: z
      .array(
        z.object({
          mountId: z.string().min(1),
          engineRef: z.string().min(1),
          inletPointOverride: vec3TupleSchema.optional(),
          hingePointOverride: vec3TupleSchema.optional(),
          nozzleAxesOverride: z.array(nozzleAxisJsonSchema).optional(),
          spinDirOverride: z.union([z.literal(1), z.literal(-1)]).optional()
        })
      )
      .min(1),
    landingGear: landingGearSystemConfigSchema,
    imuPosition: vec3TupleSchema,
    nzLimit: z.object({
      positiveG: z.number().finite().positive(),
      negativeG: z.number().finite().negative()
    })
  })
  .superRefine((val, ctx) => {
    const dt = val.integrationDtSec;
    for (const surf of ['elevator', 'aileron', 'rudder'] as const) {
      const act = val.actuators[surf];
      if (!act.allowDiscreteFallback) {
        const gate = checkActuatorStiffnessGate(act.tauSec, dt);
        if (!gate.ok) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['actuators', surf, 'tauSec'],
            message: `[${surf}] ${gate.message ?? 'Actuator stiffness gate failed'}`
          });
        }
      }
    }
  });

/**
 * 通用示意超声速验证弹资产 JSON Schema（assets/vehicles/*.json）。
 */
export const vehicleAssetSchema = z
  .object({
    schemaVersion: z.literal('1.0.0'),
    id: z.string().min(1),
    name: z.string().min(1),
    type: z.literal('vehicle'),
    units: z.literal('SI'),
    angleUnit: z.literal('rad'),
    axes: z.literal('body'),
    signConventions: signConventionsSchema,
    fidelity: fidelityTagSchema,
    provenance: provenanceSchema,
    integrationDtSec: z.number().finite().positive().default(0.0025),
    refGeometry: refGeometrySchema.extend({
      d: z.number().finite().positive()
    }),
    momentRef: vec3TupleSchema,
    airframeMass: z.object({
      id: z.string().min(1),
      massKg: z.number().finite().positive(),
      positionM: vec3TupleSchema,
      inertia: inertiaTensorJsonSchema
    }),
    propellantMass: z.object({
      id: z.string().min(1),
      initialMassKg: z.number().finite().positive(),
      maxMassKg: z.number().finite().positive(),
      positionM: vec3TupleSchema,
      fullInertia: inertiaTensorJsonSchema,
      emptyCutoffKg: z.number().finite().positive().default(0.01)
    }),
    slenderBodyAero: z.object({
      baseAreaM2: z.number().finite().positive(),
      refAreaM2: z.number().finite().positive(),
      planformAreaM2: z.number().finite().positive(),
      etaCrossflow: z.number().finite().min(0.4).max(1.0),
      bodyCpFromRefM: z.number().finite(),
      finSet: z.object({
        exposedAreaM2: z.number().finite().positive(),
        aspectRatio: z.number().finite().positive(),
        halfChordSweepRad: z.number().finite().nonnegative(),
        cpFromRefM: z.number().finite(),
        kWingOnBody: z.number().finite().min(1.0).max(2.0),
        kBodyOnWing: z.number().finite().min(0.1).max(1.0),
        kControlTotal: z.number().finite().positive(),
        finControlAreaRatio: z.number().finite().positive(),
        rollMomentArmM: z.number().finite().positive()
      }),
      machGrid: strictIncreasingGridSchema,
      caPowerOn: z.array(z.number().finite().positive()).min(2),
      caPowerOff: z.array(z.number().finite().positive()).min(2),
      clp: z.number().finite().nonpositive(),
      cmq: z.number().finite().nonpositive(),
      cnr: z.number().finite().nonpositive(),
      vMinMS: z.number().finite().positive()
    }),
    finActuators: z.object({
      pitch: controlSurfaceActuatorSchema,
      yaw: controlSurfaceActuatorSchema,
      roll: controlSurfaceActuatorSchema
    }),
    engineRef: z.string().min(1),
    trackerSensor: z.object({
      fidelityTier: z.enum(['T0', 'T1', 'T2']),
      fovRad: z.number().finite().positive(),
      gimbalLimitRad: z.number().finite().positive(),
      maxTrackRateRadS: z.number().finite().positive(),
      noiseStdRad: z.number().finite().nonnegative(),
      radomeSlope: z.number().finite(),
      lockRangeM: z.number().finite().positive(),
      minBlindRangeM: z.number().finite().nonnegative()
    }),
    launchDynamics: z.object({
      railLengthM: z.number().finite().nonnegative(),
      ejectionImpulseNs: z.number().finite().nonnegative(),
      guidanceInhibitSec: z.number().finite().nonnegative()
    }),
    imuPosition: vec3TupleSchema,
    nzLimit: z.object({
      positiveG: z.number().finite().positive(),
      negativeG: z.number().finite().negative()
    })
  })
  .superRefine((val, ctx) => {
    const aero = val.slenderBodyAero;
    const n = aero.machGrid.length;
    if (aero.caPowerOn.length !== n || aero.caPowerOff.length !== n) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['slenderBodyAero', 'caPowerOn'],
        message: 'caPowerOn and caPowerOff lengths must match machGrid'
      });
    } else {
      for (let i = 0; i < n; i++) {
        if (aero.caPowerOff[i]! < aero.caPowerOn[i]!) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['slenderBodyAero', 'caPowerOff', i],
            message: `Power-off base drag caPowerOff[${i}] (${aero.caPowerOff[i]}) must be >= caPowerOn[${i}] (${aero.caPowerOn[i]})`
          });
          break;
        }
      }
    }
    const dt = val.integrationDtSec;
    for (const ch of ['pitch', 'yaw', 'roll'] as const) {
      const act = val.finActuators[ch];
      if (!act.allowDiscreteFallback) {
        const gate = checkActuatorStiffnessGate(act.tauSec, dt);
        if (!gate.ok) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['finActuators', ch, 'tauSec'],
            message: `[${ch}] ${gate.message ?? 'Actuator stiffness gate failed'}`
          });
        }
      }
    }
  });

export type AeroTableAsset = z.infer<typeof aeroTableAssetSchema>;
export type TurbofanEngineAsset = z.infer<typeof turbofanEngineAssetSchema>;
export type SolidRocketEngineAsset = z.infer<typeof solidRocketEngineAssetSchema>;
export type EngineAsset = z.infer<typeof engineAssetSchema>;
export type AirframeAsset = z.infer<typeof airframeAssetSchema>;
export type VehicleAsset = z.infer<typeof vehicleAssetSchema>;
