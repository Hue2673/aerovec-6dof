/**
 * 资产到物理内核对象的纯函数实例化桥接器（AssetLoader）。
 *
 * 将通过 Zod Schema 校验的 JSON 资产直接构造为预分配热路径物理对象：
 * - CoupledTableModel / AeroEngine（含两层表内侧过渡带凸组合 + 表外 PostStallFallback）
 * - SlenderBodyJorgensenModel（细长体验证弹）
 * - MassPropertiesModel（骨架 + 油箱/装药 + 可剥离外挂）
 * - TurbofanEngine + TvcNozzle / SolidRocketMotor + JetVanes
 * - LandingGearSystem
 */

import { AeroEngine } from '../aero/AeroEngine.js';
import { SlenderBodyJorgensenModel } from '../aero/AnalyticalSupersonic.js';
import {
  CoupledTableModel,
  type NdAeroTable,
  type RotaryDampingTables
} from '../aero/CoupledTableModel.js';
import { PostStallFallback } from '../aero/PostStallFallback.js';
import {
  createBodyAeroCoeffs,
  zeroBodyAeroCoeffs,
  type AeroEvalInput,
  type AeroSubModel,
  type BodyAeroCoeffs,
  type FidelityTag,
  type ReferenceGeometry
} from '../aero/types.js';
import { LandingGearSystem } from '../gear/LandingGear.js';
import { MassPropertiesModel } from '../mass/MassProperties.js';
import { interiorBlendWeight } from '../math/interp.js';
import { JetVanes } from '../propulsion/JetVanes.js';
import { SolidRocketMotor } from '../propulsion/SolidRocketMotor.js';
import { TurbofanEngine, type Table2D, type Table3D } from '../propulsion/TurbofanEngine.js';
import { TvcNozzle } from '../propulsion/TvcNozzle.js';
import type { PropulsionFidelity } from '../propulsion/types.js';
import {
  aeroTableAssetSchema,
  airframeAssetSchema,
  engineAssetSchema,
  vehicleAssetSchema,
  type AeroTableAsset,
  type AirframeAsset,
  type EngineAsset,
  type SolidRocketEngineAsset,
  type TurbofanEngineAsset,
  type VehicleAsset
} from './assetSchemas.js';

function toPropulsionFidelity(tag: FidelityTag): PropulsionFidelity {
  return tag === 'placeholder' ? 'illustrative' : tag;
}

function toRefGeom(rg: { S: number; b: number; cbar: number; d?: number }): ReferenceGeometry {
  return {
    wingAreaM2: rg.S,
    wingSpanM: rg.b,
    meanChordM: rg.cbar,
    refDiameterM: rg.d
  };
}

function toNdTable(raw: AeroTableAsset['c1Tables'][number]): NdAeroTable {
  return {
    axes: raw.axes.map((ax) => ({
      variable: ax.variable,
      grid: new Float64Array(ax.grid),
      mirrorAbs: ax.mirrorAbs,
      oddSymmetry: ax.oddSymmetry
    })),
    values: new Float64Array(raw.values),
    linearScaleVar: raw.linearScaleVar
  };
}

function toDamping(raw: AeroTableAsset['damping']): RotaryDampingTables {
  return {
    alphaGridRad: new Float64Array(raw.alphaGridRad),
    cxq: raw.cxq ? new Float64Array(raw.cxq) : undefined,
    cyp: raw.cyp ? new Float64Array(raw.cyp) : undefined,
    cyr: raw.cyr ? new Float64Array(raw.cyr) : undefined,
    czq: raw.czq ? new Float64Array(raw.czq) : undefined,
    clp: raw.clp ? new Float64Array(raw.clp) : undefined,
    clr: raw.clr ? new Float64Array(raw.clr) : undefined,
    cmq: raw.cmq ? new Float64Array(raw.cmq) : undefined,
    cmadot: raw.cmadot ? new Float64Array(raw.cmadot) : undefined,
    cmAlphaDotMergedInCmq: raw.cmAlphaDotMergedInCmq,
    cnp: raw.cnp ? new Float64Array(raw.cnp) : undefined,
    cnr: raw.cnr ? new Float64Array(raw.cnr) : undefined,
    vMinMS: raw.vMinMS
  };
}

/**
 * 将已校验的 AeroTableAsset 转换为热路径 CoupledTableModel。
 */
export function buildCoupledTableModelFromAsset(rawAsset: unknown): CoupledTableModel {
  const asset = aeroTableAssetSchema.parse(rawAsset);
  return new CoupledTableModel({
    fidelity: asset.fidelity,
    axes: asset.axes,
    geometry: toRefGeom(asset.refGeometry),
    c1Tables: asset.c1Tables.map(toNdTable),
    c2Tables: asset.c2Tables.map(toNdTable),
    c3Tables: asset.c3Tables.map(toNdTable),
    clTables: asset.clTables.map(toNdTable),
    cmTables: asset.cmTables.map(toNdTable),
    cnTables: asset.cnTables.map(toNdTable),
    damping: toDamping(asset.damping),
    rotaryBalance: asset.rotaryBalance
      ? {
          clTable: asset.rotaryBalance.clTable ? toNdTable(asset.rotaryBalance.clTable) : undefined,
          cmTable: asset.rotaryBalance.cmTable ? toNdTable(asset.rotaryBalance.cmTable) : undefined,
          cnTable: asset.rotaryBalance.cnTable ? toNdTable(asset.rotaryBalance.cnTable) : undefined
        }
      : undefined
  });
}

/**
 * 内部合成扩展表 + 表外兜底凸组合子模型（零堆分配，严格满足内侧过渡带无表外外推）。
 */
class SecondaryExtensionBlendModel implements AeroSubModel {
  public readonly fidelity: FidelityTag;
  private readonly extModel: CoupledTableModel;
  private readonly fallback: PostStallFallback;
  private readonly extAsset: AeroTableAsset;
  private readonly extTmp: BodyAeroCoeffs = createBodyAeroCoeffs();
  private readonly fbTmp: BodyAeroCoeffs = createBodyAeroCoeffs();

  constructor(extAsset: AeroTableAsset, fallback: PostStallFallback) {
    this.extAsset = extAsset;
    this.fidelity = extAsset.fidelity;
    this.extModel = buildCoupledTableModelFromAsset(extAsset);
    this.fallback = fallback;
  }

  public evaluateBodyCoeffs(input: AeroEvalInput, out: BodyAeroCoeffs): void {
    const v = this.extAsset.validity;
    const tw = this.extAsset.transitionWidth;
    const wA = interiorBlendWeight(input.alphaRad, v.alpha[0], v.alpha[1], tw.dAlpha);
    const wB = interiorBlendWeight(input.betaRad, v.beta[0], v.beta[1], tw.dBeta);
    const wM = interiorBlendWeight(input.mach, v.mach[0], v.mach[1], tw.dMach);
    const w = wA * wB * wM;

    if (w > 0) {
      this.extModel.evaluateBodyCoeffs(input, this.extTmp);
    } else {
      zeroBodyAeroCoeffs(this.extTmp);
    }
    if (w < 1) {
      this.fallback.evaluateBodyCoeffs(input, this.fbTmp);
    } else {
      zeroBodyAeroCoeffs(this.fbTmp);
    }

    const omw = 1 - w;
    out.cx = w * this.extTmp.cx + omw * this.fbTmp.cx;
    out.cy = w * this.extTmp.cy + omw * this.fbTmp.cy;
    out.cz = w * this.extTmp.cz + omw * this.fbTmp.cz;
    out.cl = w * this.extTmp.cl + omw * this.fbTmp.cl;
    out.cm = w * this.extTmp.cm + omw * this.fbTmp.cm;
    out.cn = w * this.extTmp.cn + omw * this.fbTmp.cn;
  }
}

/**
 * 组装战机完整 AeroEngine（主风洞/示意表 + 可选合成超声速扩展表 + 全向 PostStallFallback + 地面效应 + 外挂阻力）。
 */
export function buildAirframeAeroEngine(
  rawAirframe: unknown,
  rawPrimaryTable: unknown,
  rawSupersonicExtension?: unknown
): AeroEngine {
  const airframe = airframeAssetSchema.parse(rawAirframe);
  const primaryAsset = aeroTableAssetSchema.parse(rawPrimaryTable);
  const geom = toRefGeom(airframe.refGeometry);

  const primaryModel = buildCoupledTableModelFromAsset(primaryAsset);
  const postStall = new PostStallFallback({
    fidelity: 'parametric_open',
    geometry: geom,
    cd90: airframe.fallback.CD90,
    cnMax: airframe.fallback.CNmax,
    cx0: airframe.fallback.cx0,
    cyMax: airframe.fallback.cyMax,
    clpSat: airframe.fallback.clpSat,
    cmqSat: airframe.fallback.cmqSat,
    cnrSat: airframe.fallback.cnrSat,
    vMinMS: airframe.fallback.vMinMS,
    strips: airframe.fallback.strips.map((st) => ({
      posFromMomentRefM: st.pos,
      chordM: st.chord,
      spanM: st.span,
      cla: st.cla,
      normalAxis: st.normalAxis
    }))
  });

  const fallbackModel: AeroSubModel = rawSupersonicExtension
    ? new SecondaryExtensionBlendModel(aeroTableAssetSchema.parse(rawSupersonicExtension), postStall)
    : postStall;

  return new AeroEngine({
    geometry: geom,
    momentRefM: airframe.momentRef,
    primaryModel,
    fallbackModel,
    validity: {
      alphaMinRad: primaryAsset.validity.alpha[0],
      alphaMaxRad: primaryAsset.validity.alpha[1],
      betaMinRad: primaryAsset.validity.beta[0],
      betaMaxRad: primaryAsset.validity.beta[1],
      machMin: primaryAsset.validity.mach[0],
      machMax: primaryAsset.validity.mach[1]
    },
    transitionWidth: {
      dAlphaRad: primaryAsset.transitionWidth.dAlpha,
      dBetaRad: primaryAsset.transitionWidth.dBeta,
      dMach: primaryAsset.transitionWidth.dMach
    },
    groundEffect: {
      enabled: true,
      oswaldE: airframe.groundEffect.e,
      aspectRatio: airframe.groundEffect.AR,
      kDownwash: airframe.groundEffect.kDownwash,
      etaMin: airframe.groundEffect.etaMin,
      alphaAttachFullRad: airframe.groundEffect.alphaStallStartRad,
      alphaAttachZeroRad: airframe.groundEffect.alphaStallFullRad
    },
    stores: airframe.hardpoints.map((hp) => ({
      id: hp.id,
      attached: hp.attached,
      cdSubsonic: hp.cdSubsonic,
      cdTransonicPeak: hp.cdTransonicPeak,
      cdSupersonic: hp.cdSupersonic
    }))
  });
}

/**
 * 从战机资产构建动态质量与完整 3x3 惯量模型（含 I_xz）。
 */
export function buildMassModelFromAirframe(rawAirframe: unknown): MassPropertiesModel {
  const airframe = airframeAssetSchema.parse(rawAirframe);
  return new MassPropertiesModel({
    airframe: airframe.airframeMass,
    variableMasses: airframe.fuelTanks.map((tank) => ({
      id: tank.id,
      initialMassKg: tank.initialMassKg,
      maxMassKg: tank.maxMassKg,
      fullPositionM: tank.positionM,
      fullInertia: tank.fullInertia,
      emptyCutoffKg: tank.emptyCutoffKg
    })),
    stores: airframe.hardpoints.map((hp) => ({
      id: hp.id,
      massKg: hp.massKg,
      positionM: hp.positionM,
      inertia: hp.inertia,
      attached: hp.attached
    }))
  });
}

function toTable3D(t: TurbofanEngineAsset['F_gross']): Table3D {
  return {
    machGrid: new Float64Array(t.machGrid),
    altitudeGridM: new Float64Array(t.altitudeGridM),
    plaGrid: new Float64Array(t.plaGrid),
    values: new Float64Array(t.values)
  };
}

function toTable2D(t: { machGrid: number[]; altitudeGridM: number[]; values: number[] }): Table2D {
  return {
    machGrid: new Float64Array(t.machGrid),
    altitudeGridM: new Float64Array(t.altitudeGridM),
    values: new Float64Array(t.values)
  };
}

export interface BuiltTurbofanUnit {
  readonly mountId: string;
  readonly engine: TurbofanEngine;
  readonly nozzle: TvcNozzle;
}

/**
 * 从战机与涡扇资产构建全部发动机 + 矢量喷口实例（支持双发镜像坐标与外倾轴覆盖）。
 */
export function buildAirframeTurbofanUnits(
  rawAirframe: unknown,
  engineAssetMap: Readonly<Record<string, unknown>>
): BuiltTurbofanUnit[] {
  const airframe = airframeAssetSchema.parse(rawAirframe);
  return airframe.engines.map((mount) => {
    const rawEng = engineAssetMap[mount.engineRef];
    if (!rawEng) {
      throw new Error(`Missing engine asset "${mount.engineRef}" for mount "${mount.mountId}"`);
    }
    const eng = engineAssetSchema.parse(rawEng);
    if (eng.kind !== 'turbofan') {
      throw new Error(`Expected turbofan engine for airframe mount "${mount.mountId}", got "${eng.kind}"`);
    }
    const engine = new TurbofanEngine({
      id: `${eng.id}:${mount.mountId}`,
      fidelity: toPropulsionFidelity(eng.fidelity),
      provenance: eng.provenance.sourceTitle,
      grossThrustTable: toTable3D(eng.F_gross),
      airMassFlowTable: toTable3D(eng.mdot_air),
      idleThrustN: eng.idleThrust,
      plaMap: {
        throttleGrid: new Float64Array(eng.plaMap.throttleGrid),
        plaValues: new Float64Array(eng.plaMap.plaValues)
      },
      sfcTable: typeof eng.sfcTable === 'number' ? eng.sfcTable : toTable2D(eng.sfcTable),
      afterburner: eng.afterburner
        ? {
            milMaxPla: eng.afterburner.milMaxPla,
            ignitePla: eng.afterburner.ignitePla,
            extinguishPla: eng.afterburner.extinguishPla,
            ignitionDelaySec: eng.afterburner.ignitionDelaySec,
            minSpoolForIgnition: eng.afterburner.minSpoolForIgnition,
            afterburnerFuelFlowKgS:
              typeof eng.afterburner.afterburnerFuelFlow === 'number'
                ? eng.afterburner.afterburnerFuelFlow
                : toTable2D(eng.afterburner.afterburnerFuelFlow)
          }
        : undefined,
      inletPoint: mount.inletPointOverride ?? eng.inletPoint,
      inletDistortion: eng.inletDistortion,
      spool: eng.spool,
      rotor: {
        inertiaKgM2: eng.rotor.inertia,
        maxRpm: eng.rotor.maxRpm,
        idleRpmRatio: eng.rotor.idleRpmRatio,
        axis: eng.rotor.axis,
        spinDir: mount.spinDirOverride ?? eng.rotor.spinDir
      }
    });

    const nozzle = new TvcNozzle({
      id: `${eng.id}:${mount.mountId}:nozzle`,
      hingePoint: mount.hingePointOverride ?? eng.hingePoint,
      thrustLineAngles: eng.thrustLineAngles,
      nozzleAxes: mount.nozzleAxesOverride ?? eng.nozzleAxes,
      coneLimitRad: eng.coneLimitRad,
      kLoss: eng.kLoss
    });

    return { mountId: mount.mountId, engine, nozzle };
  });
}

export function buildLandingGearFromAirframe(rawAirframe: unknown): LandingGearSystem {
  const airframe = airframeAssetSchema.parse(rawAirframe);
  return new LandingGearSystem(airframe.landingGear);
}

/**
 * 构建通用超声速验证弹的完整物理部件（质量 + 细长体 Jorgensen/Nielsen 气动 + 固体火箭 + 可选燃气舵）。
 */
export function buildVehiclePhysicsComponents(
  rawVehicle: unknown,
  rawEngine: unknown
): {
  readonly vehicle: VehicleAsset;
  readonly engineAsset: SolidRocketEngineAsset;
  readonly massModel: MassPropertiesModel;
  readonly aeroEngine: AeroEngine;
  readonly motor: SolidRocketMotor;
  readonly jetVanes?: JetVanes;
} {
  const vehicle = vehicleAssetSchema.parse(rawVehicle);
  const parsedEng = engineAssetSchema.parse(rawEngine);
  if (parsedEng.kind !== 'solid_rocket') {
    throw new Error(`Expected solid_rocket engine for vehicle "${vehicle.id}", got "${parsedEng.kind}"`);
  }

  const propSched = parsedEng.propellantSchedule;
  const fullPropPositionM: readonly [number, number, number] =
    propSched && propSched.fractionGrid.length > 0
      ? [
          propSched.cgXM[propSched.fractionGrid.length - 1]!,
          propSched.cgYM[propSched.fractionGrid.length - 1]!,
          propSched.cgZM[propSched.fractionGrid.length - 1]!
        ]
      : vehicle.propellantMass.positionM;
  const emptyPropPositionM: readonly [number, number, number] | undefined =
    propSched && propSched.fractionGrid.length > 0
      ? [propSched.cgXM[0]!, propSched.cgYM[0]!, propSched.cgZM[0]!]
      : undefined;

  const massModel = new MassPropertiesModel({
    airframe: vehicle.airframeMass,
    variableMasses: [
      {
        id: vehicle.propellantMass.id,
        initialMassKg: vehicle.propellantMass.initialMassKg,
        maxMassKg: vehicle.propellantMass.maxMassKg,
        fullPositionM: fullPropPositionM,
        emptyPositionM: emptyPropPositionM,
        fullInertia: vehicle.propellantMass.fullInertia,
        emptyCutoffKg: vehicle.propellantMass.emptyCutoffKg
      }
    ]
  });

  const geom = toRefGeom(vehicle.refGeometry);
  const slenderModel = new SlenderBodyJorgensenModel({
    fidelity: vehicle.fidelity,
    geometry: geom,
    baseAreaM2: vehicle.slenderBodyAero.baseAreaM2,
    refAreaM2: vehicle.slenderBodyAero.refAreaM2,
    planformAreaM2: vehicle.slenderBodyAero.planformAreaM2,
    etaCrossflow: vehicle.slenderBodyAero.etaCrossflow,
    bodyCpFromRefM: vehicle.slenderBodyAero.bodyCpFromRefM,
    finSet: vehicle.slenderBodyAero.finSet,
    machGrid: new Float64Array(vehicle.slenderBodyAero.machGrid),
    caPowerOn: new Float64Array(vehicle.slenderBodyAero.caPowerOn),
    caPowerOff: new Float64Array(vehicle.slenderBodyAero.caPowerOff),
    clp: vehicle.slenderBodyAero.clp,
    cmq: vehicle.slenderBodyAero.cmq,
    cnr: vehicle.slenderBodyAero.cnr,
    vMinMS: vehicle.slenderBodyAero.vMinMS
  });

  const aeroEngine = new AeroEngine({
    geometry: geom,
    momentRefM: vehicle.momentRef,
    primaryModel: slenderModel
  });

  const motor = new SolidRocketMotor({
    id: parsedEng.id,
    fidelity: toPropulsionFidelity(parsedEng.fidelity),
    provenance: parsedEng.provenance.sourceTitle,
    timeGridSec: new Float64Array(parsedEng.timeGridSec),
    seaLevelThrustN: new Float64Array(parsedEng.seaLevelThrustN),
    massFlowRateKgS: new Float64Array(parsedEng.massFlowRateKgS),
    burnTimeSec: parsedEng.burnTimeSec,
    nozzleExitAreaM2: parsedEng.Ae,
    nozzleExitPointM: parsedEng.nozzleExitPointM,
    thrustLineAngles: parsedEng.thrustLineAngles,
    initialPropellantMassKg: parsedEng.initialPropellantMassKg,
    propellantSchedule: parsedEng.propellantSchedule
      ? {
          fractionGrid: new Float64Array(parsedEng.propellantSchedule.fractionGrid),
          cgXM: new Float64Array(parsedEng.propellantSchedule.cgXM),
          cgYM: new Float64Array(parsedEng.propellantSchedule.cgYM),
          cgZM: new Float64Array(parsedEng.propellantSchedule.cgZM),
          ixxKgM2: new Float64Array(parsedEng.propellantSchedule.ixxKgM2),
          iyyKgM2: new Float64Array(parsedEng.propellantSchedule.iyyKgM2),
          izzKgM2: new Float64Array(parsedEng.propellantSchedule.izzKgM2)
        }
      : undefined
  });

  const jetVanes = parsedEng.jetVanes
    ? new JetVanes({
        id: parsedEng.jetVanes.id,
        intrinsicLossFraction: parsedEng.jetVanes.intrinsicLossFraction,
        nozzlePointM: parsedEng.jetVanes.nozzlePointM,
        thrustLineAngles: parsedEng.thrustLineAngles,
        vanes: parsedEng.jetVanes.vanes
      })
    : undefined;

  return {
    vehicle,
    engineAsset: parsedEng,
    massModel,
    aeroEngine,
    motor,
    jetVanes
  };
}
