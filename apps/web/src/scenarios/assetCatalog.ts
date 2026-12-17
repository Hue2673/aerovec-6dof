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

import type { FighterFcsMode } from '@aerovec/core/fcs';
import { SimulationWorld } from '@aerovec/core/world';

export type AirframeKind = 'f16' | 'fa18_harv' | 'su35';
export type VehicleKind = 'sr_tvc' | 'mr_glide';

export type ScenarioId =
  | 'f16_combat_cruise'
  | 'f16_runway_takeoff'
  | 'f16_supersonic_dash'
  | 'fa18_harv_poststall'
  | 'su35_canted_tvc';

export interface ScenarioVehicleSpec {
  readonly id: string;
  readonly kind: VehicleKind;
  readonly label: string;
  readonly hardpointId: string;
  readonly targetId?: string;
  readonly guidanceMode: 'direct_apn' | 'loft_then_apn';
}

export interface ScenarioDescriptor {
  readonly id: ScenarioId;
  readonly name: string;
  readonly shortName: string;
  readonly description: string;
  readonly airframeKind: AirframeKind;
  readonly airframeLabel: string;
  readonly defaultMode: FighterFcsMode;
  readonly initialMach: number;
  readonly initialAltitudeM: number;
  readonly initialThrottle?: number;
  readonly initialGearDeployed: boolean;
  readonly autoTrim: boolean;
  readonly disableGroundContact: boolean;
  readonly vehicles: readonly ScenarioVehicleSpec[];
  readonly targets: readonly {
    readonly id: string;
    readonly label: string;
    readonly initialPosNedM: readonly [number, number, number];
    readonly initialVelNedMS: readonly [number, number, number];
    readonly accelNedMS2?: readonly [number, number, number];
  }[];
  readonly fidelityNote: string;
}

export interface ScenarioRuntimeMeta {
  readonly scenarioId: ScenarioId;
  readonly scenarioIndex: number;
  readonly airframeKind: AirframeKind;
  readonly airframeName: string;
  readonly fighterId: string;
  readonly engineCount: number;
  readonly nozzleAxisCount: number;
  readonly hardpointCount: number;
  readonly vehicleIds: readonly string[];
  readonly vehicleKinds: readonly VehicleKind[];
  readonly vehicleLabels: readonly string[];
  readonly targetIds: readonly string[];
  readonly initialThrottle: number;
  readonly initialGearDeployed: boolean;
  readonly defaultMode: FighterFcsMode;
  readonly provenanceAssetCount: number;
}

export const ALL_SCENARIOS: readonly ScenarioDescriptor[] = [
  {
    id: 'f16_combat_cruise',
    name: 'F-16C 亚声速巡航与近距弹发射',
    shortName: 'F-16 巡航挂弹',
    description: 'NASA TP-1538 风洞核心区（Ma 0.48 / 3000m），翼尖挂 2 枚近距燃气舵验证弹，推满油门可跨入合成超声速层。',
    airframeKind: 'f16',
    airframeLabel: 'F-16A/C (AVEN)',
    defaultMode: 'normal',
    initialMach: 0.48,
    initialAltitudeM: 3000,
    initialGearDeployed: false,
    autoTrim: true,
    disableGroundContact: false,
    vehicles: [
      {
        id: 'sr_left',
        kind: 'sr_tvc',
        label: 'SR-TVC 左翼尖',
        hardpointId: 'wingtip_left',
        targetId: 'tgt_1',
        guidanceMode: 'direct_apn'
      },
      {
        id: 'sr_right',
        kind: 'sr_tvc',
        label: 'SR-TVC 右翼尖',
        hardpointId: 'wingtip_right',
        targetId: 'tgt_1',
        guidanceMode: 'direct_apn'
      }
    ],
    targets: [
      {
        id: 'tgt_1',
        label: '空中靶机 Alpha',
        initialPosNedM: [4200, 380, -3150],
        initialVelNedMS: [175, -18, 0]
      }
    ],
    fidelityNote: 'wind_tunnel (M<=0.6) -> synthetic_extension (M>0.6)'
  },
  {
    id: 'f16_runway_takeoff',
    name: 'F-16C 跑道起飞（800Hz 接地子步）',
    shortName: 'F-16 跑道起飞',
    description: '主轮与前轮静置跑道（z=0），开启松弛长度+刷毛轮胎与 McCormick 地面效应；推满油门滑跑拉杆离地。',
    airframeKind: 'f16',
    airframeLabel: 'F-16A/C (AVEN)',
    defaultMode: 'normal',
    initialMach: 0.0,
    initialAltitudeM: 1.92,
    initialThrottle: 0.0,
    initialGearDeployed: true,
    autoTrim: false,
    disableGroundContact: false,
    vehicles: [
      {
        id: 'sr_left',
        kind: 'sr_tvc',
        label: 'SR-TVC 左翼尖',
        hardpointId: 'wingtip_left',
        targetId: 'tgt_1',
        guidanceMode: 'direct_apn'
      },
      {
        id: 'sr_right',
        kind: 'sr_tvc',
        label: 'SR-TVC 右翼尖',
        hardpointId: 'wingtip_right',
        targetId: 'tgt_1',
        guidanceMode: 'direct_apn'
      }
    ],
    targets: [
      {
        id: 'tgt_1',
        label: '空域校准靶标',
        initialPosNedM: [6500, 0, -1800],
        initialVelNedMS: [140, 0, 0]
      }
    ],
    fidelityNote: 'wind_tunnel (NASA TP-1538) + IGE + 800Hz gear'
  },
  {
    id: 'f16_supersonic_dash',
    name: 'F-16C 跨/超声速合成扩展层冲刺',
    shortName: 'F-16 超声速',
    description: '海拔 5000m / Ma 1.15，直接处于三维超声速合成扩展层，用于验证 HUD 合成数据徽标与跨声速阻尼。',
    airframeKind: 'f16',
    airframeLabel: 'F-16A/C (AVEN)',
    defaultMode: 'normal',
    initialMach: 1.15,
    initialAltitudeM: 5000,
    initialGearDeployed: false,
    autoTrim: true,
    disableGroundContact: false,
    vehicles: [
      {
        id: 'sr_left',
        kind: 'sr_tvc',
        label: 'SR-TVC 左翼尖',
        hardpointId: 'wingtip_left',
        targetId: 'tgt_1',
        guidanceMode: 'direct_apn'
      },
      {
        id: 'sr_right',
        kind: 'sr_tvc',
        label: 'SR-TVC 右翼尖',
        hardpointId: 'wingtip_right',
        targetId: 'tgt_1',
        guidanceMode: 'direct_apn'
      }
    ],
    targets: [
      {
        id: 'tgt_1',
        label: '高速靶机 Bravo',
        initialPosNedM: [6200, -450, -5200],
        initialVelNedMS: [260, 12, 0]
      }
    ],
    fidelityNote: 'synthetic_extension (M in [0.55, 2.0])'
  },
  {
    id: 'fa18_harv_poststall',
    name: 'F/A-18 HARV 过失速大迎角矢量演示',
    shortName: 'HARV 过失速',
    description: 'NASA TM-107601 构型 + 双发全向偏流片 TVCS（示意气动表），默认进入 post_stall 模式体验 70° 大迎角机动。',
    airframeKind: 'fa18_harv',
    airframeLabel: 'F/A-18 HARV (TVCS)',
    defaultMode: 'post_stall',
    initialMach: 0.36,
    initialAltitudeM: 3200,
    initialGearDeployed: false,
    autoTrim: true,
    disableGroundContact: true,
    vehicles: [],
    targets: [
      {
        id: 'tgt_1',
        label: '机动参考标',
        initialPosNedM: [3000, 500, -3200],
        initialVelNedMS: [110, 0, 0]
      }
    ],
    fidelityNote: 'illustrative (Option A) + NASA TM-107601 TVCS'
  },
  {
    id: 'su35_canted_tvc',
    name: 'Su-35 外倾 32° 双矢量 + 中距高抛弹',
    shortName: 'Su-35 32°矢量',
    description: '双发镜向外倾 32° 单平面矢量喷口（秩-2 控制分配）与中距双推力高抛滑翔验证弹（示意模型）。',
    airframeKind: 'su35',
    airframeLabel: 'Su-35S (32° Canted)',
    defaultMode: 'normal',
    initialMach: 0.58,
    initialAltitudeM: 4500,
    initialGearDeployed: false,
    autoTrim: true,
    disableGroundContact: false,
    vehicles: [
      {
        id: 'mr_left',
        kind: 'mr_glide',
        label: 'MR-Glide 左外挂',
        hardpointId: 'pylon_left_outboard',
        targetId: 'tgt_1',
        guidanceMode: 'loft_then_apn'
      },
      {
        id: 'mr_right',
        kind: 'mr_glide',
        label: 'MR-Glide 右外挂',
        hardpointId: 'pylon_right_outboard',
        targetId: 'tgt_1',
        guidanceMode: 'loft_then_apn'
      }
    ],
    targets: [
      {
        id: 'tgt_1',
        label: '远距靶机 Charlie',
        initialPosNedM: [14500, 900, -5800],
        initialVelNedMS: [210, -25, 0]
      }
    ],
    fidelityNote: 'illustrative (32° canted rank-2 TVC + MR loft)'
  }
];

export const SCENARIO_MAP: Readonly<Record<ScenarioId, ScenarioDescriptor>> = {
  f16_combat_cruise: ALL_SCENARIOS[0]!,
  f16_runway_takeoff: ALL_SCENARIOS[1]!,
  f16_supersonic_dash: ALL_SCENARIOS[2]!,
  fa18_harv_poststall: ALL_SCENARIOS[3]!,
  su35_canted_tvc: ALL_SCENARIOS[4]!
};

export function getScenarioIndex(id: ScenarioId): number {
  const idx = ALL_SCENARIOS.findIndex((s) => s.id === id);
  return idx >= 0 ? idx : 0;
}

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
