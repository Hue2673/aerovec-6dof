import f16SubsonicAero from '@assets/aerotables/f16_tp1538_subsonic.json';
import f16SupersonicAero from '@assets/aerotables/f16_synthetic_supersonic.json';
import fa18HarvAero from '@assets/aerotables/fa18_harv_nasa.json';
import su35Aero from '@assets/aerotables/su35_illustrative.json';

import f110Engine from '@assets/engines/f110_aven_parametric.json';
import f404Engine from '@assets/engines/f404_harv_vanes.json';
import al41Engine from '@assets/engines/al41f1s_canted.json';
import srTvcMotor from '@assets/engines/sr_tvc_motor.json';
import mrGlideMotor from '@assets/engines/mr_glide_motor.json';

import f16Airframe from '@assets/airframes/f16_baseline.json';
import fa18HarvAirframe from '@assets/airframes/fa18_harv_tvc.json';
import su35Airframe from '@assets/airframes/su35_illustrative.json';

import srTvcVehicle from '@assets/vehicles/generic_sr_tvc_vehicle.json';
import mrGlideVehicle from '@assets/vehicles/generic_mr_glide_vehicle.json';
import provenanceManifest from '@assets/PROVENANCE_MANIFEST.json';

import { SimulationWorld } from '@aerovec/core/world';
import {
  ALL_SCENARIOS,
  getScenarioIndex,
  SCENARIO_MAP,
  type ScenarioDescriptor,
  type ScenarioId,
  type ScenarioRuntimeMeta
} from './scenarioCatalog.js';

export {
  ALL_SCENARIOS,
  getScenarioIndex,
  SCENARIO_MAP,
  type AirframeKind,
  type ScenarioDescriptor,
  type ScenarioId,
  type ScenarioRuntimeMeta,
  type ScenarioVehicleSpec,
  type VehicleKind
} from './scenarioCatalog.js';

export interface BuildScenarioOptions {
  readonly seed?: number;
  readonly enableDryden?: boolean;
  readonly noisySensors?: boolean;
}

export interface BuiltScenarioWorld {
  readonly world: SimulationWorld;
  readonly descriptor: ScenarioDescriptor;
  readonly meta: ScenarioRuntimeMeta;
}

const AIRFRAME_BUNDLE = {
  f16: {
    airframe: f16Airframe,
    primaryAero: f16SubsonicAero,
    supersonicAero: f16SupersonicAero,
    engines: { f110_aven_parametric: f110Engine }
  },
  fa18_harv: {
    airframe: fa18HarvAirframe,
    primaryAero: fa18HarvAero,
    supersonicAero: undefined,
    engines: { f404_harv_vanes: f404Engine }
  },
  su35: {
    airframe: su35Airframe,
    primaryAero: su35Aero,
    supersonicAero: undefined,
    engines: { al41f1s_canted: al41Engine }
  }
} as const;

const VEHICLE_BUNDLE = {
  sr_tvc: {
    vehicleAsset: srTvcVehicle,
    engineAsset: srTvcMotor
  },
  mr_glide: {
    vehicleAsset: mrGlideVehicle,
    engineAsset: mrGlideMotor
  }
} as const;

export const PROVENANCE_ASSET_COUNT = Array.isArray(
  (provenanceManifest as { assets?: unknown[] }).assets
)
  ? (provenanceManifest as { assets: unknown[] }).assets.length
  : 14;

/**
 * 按确定性场景清单构造完整 SimulationWorld（Worker 首次初始化与看门狗重建均调用此函数，
 * 确保 importSnapshot() 前实体 ID 与状态维度严格一致）。
 */
export function buildWorldForScenario(
  scenarioId: ScenarioId,
  options: BuildScenarioOptions = {}
): BuiltScenarioWorld {
  const descriptor = SCENARIO_MAP[scenarioId] ?? ALL_SCENARIOS[0]!;
  const bundle = AIRFRAME_BUNDLE[descriptor.airframeKind];

  const world = new SimulationWorld({
    masterRateHz: 400,
    seed: options.seed ?? 202604,
    disableGroundContact: descriptor.disableGroundContact,
    enableDrydenTurbulence: options.enableDryden ?? true
  });

  for (const tgt of descriptor.targets) {
    world.addTarget({
      id: tgt.id,
      initialPosNedM: tgt.initialPosNedM,
      initialVelNedMS: tgt.initialVelNedMS,
      accelNedMS2: tgt.accelNedMS2
    });
  }

  const fighterId = 'fighter_1';
  world.addFighter({
    id: fighterId,
    airframe: bundle.airframe,
    primaryAero: bundle.primaryAero,
    supersonicAero: bundle.supersonicAero,
    engines: bundle.engines,
    initialMach: descriptor.initialMach,
    initialAltitudeM: descriptor.initialAltitudeM,
    initialThrottle: descriptor.initialThrottle,
    initialGearDeployed: descriptor.initialGearDeployed,
    autoTrim: descriptor.autoTrim,
    enableFcs: true,
    sensor: {
      noisy: options.noisySensors ?? false,
      delaySec: options.noisySensors ? 0.01 : 0,
      useEccentricImu: true
    }
  });

  // 应用默认飞控模式与初始配平油门
  const initialView = world.getFighterRuntimeView(fighterId);
  world.setFighterPilotCommand(fighterId, {
    mode: descriptor.defaultMode,
    pitchStick: 0,
    rollStick: 0,
    yawPedal: 0,
    throttle: initialView.throttle
  });

  for (const v of descriptor.vehicles) {
    const vb = VEHICLE_BUNDLE[v.kind];
    world.mountVehicleOnFighter({
      id: v.id,
      carrierId: fighterId,
      hardpointId: v.hardpointId,
      vehicleAsset: vb.vehicleAsset,
      engineAsset: vb.engineAsset,
      targetId: v.targetId,
      guidanceMode: v.guidanceMode,
      sensor: {
        noisy: options.noisySensors ?? false,
        delaySec: options.noisySensors ? 0.005 : 0
      }
    });
  }

  const afterMountView = world.getFighterRuntimeView(fighterId);
  const meta: ScenarioRuntimeMeta = {
    scenarioId: descriptor.id,
    scenarioIndex: getScenarioIndex(descriptor.id),
    airframeKind: descriptor.airframeKind,
    airframeName: bundle.airframe.name,
    fighterId,
    engineCount: afterMountView.engineCount,
    nozzleAxisCount: afterMountView.nozzleAxisCount,
    hardpointCount: bundle.airframe.hardpoints.length,
    vehicleIds: descriptor.vehicles.map((v) => v.id),
    vehicleKinds: descriptor.vehicles.map((v) => v.kind),
    vehicleLabels: descriptor.vehicles.map((v) => v.label),
    targetIds: descriptor.targets.map((t) => t.id),
    initialThrottle: afterMountView.throttle,
    initialGearDeployed: descriptor.initialGearDeployed,
    defaultMode: descriptor.defaultMode,
    provenanceAssetCount: PROVENANCE_ASSET_COUNT
  };

  return { world, descriptor, meta };
}
