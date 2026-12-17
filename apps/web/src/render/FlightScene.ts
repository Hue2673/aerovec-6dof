import * as THREE from 'three';
import type { AirframeKind, ScenarioRuntimeMeta } from '../scenarios/assetCatalog.js';
import {
  MAX_TELEMETRY_TARGETS,
  MAX_TELEMETRY_VEHICLES,
  T_OFF_ACTIVE,
  T_OFF_POS_D,
  T_OFF_POS_E,
  T_OFF_POS_N,
  TARGET_BLOCK_STRIDE,
  TF_F_AB_MASK,
  TF_F_DELTA_A,
  TF_F_DELTA_E,
  TF_F_DELTA_R,
  TF_F_GEAR_DEPLOYED,
  TF_F_NOZZLE_0,
  TF_F_NOZZLE_1,
  TF_F_NOZZLE_2,
  TF_F_NOZZLE_3,
  TF_F_NOZZLE_COUNT,
  TF_F_POS_D,
  TF_F_POS_E,
  TF_F_POS_N,
  TF_F_Q0,
  TF_F_Q1,
  TF_F_Q2,
  TF_F_Q3,
  TF_F_SPOOL,
  TF_F_THROTTLE,
  TF_F_VEL_D,
  TF_F_VEL_E,
  TF_F_VEL_N,
  TF_TARGET_COUNT,
  TF_TARGETS_OFFSET,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_BURNING,
  V_FLAG_MOUNTED,
  V_OFF_FIN_E,
  V_OFF_FIN_R,
  V_OFF_FLAGS,
  V_OFF_POS_D,
  V_OFF_POS_E,
  V_OFF_POS_N,
  V_OFF_Q0,
  V_OFF_Q1,
  V_OFF_Q2,
  V_OFF_Q3,
  VEHICLE_BLOCK_STRIDE
} from '../worker/simProtocol.js';

export type CameraMode = 'chase' | 'cockpit' | 'orbit' | 'missile';

interface NozzleRig {
  readonly pivot: THREE.Group;
  readonly flame: THREE.Mesh;
  readonly cantRollRad: number;
}

interface FighterRig {
  readonly root: THREE.Group;
  readonly kind: AirframeKind;
  readonly leftElevator: THREE.Group;
  readonly rightElevator: THREE.Group;
  readonly leftAileron: THREE.Group;
  readonly rightAileron: THREE.Group;
  readonly rudders: THREE.Group[];
  readonly nozzles: NozzleRig[];
  readonly gearGroup: THREE.Group;
  readonly hardpointAnchors: THREE.Vector3[];
}

interface VehicleRig {
  readonly root: THREE.Group;
  readonly flame: THREE.Mesh;
  readonly fins: THREE.Group[];
  readonly trailLine: THREE.Line;
  readonly trailNed: Float64Array;
  readonly trailPosAttr: THREE.BufferAttribute;
  trailCount: number;
  trailHead: number;
  lastTrailN: number;
  lastTrailE: number;
  lastTrailD: number;
}

const FIGHTER_TRAIL_POINTS = 260;
const VEHICLE_TRAIL_POINTS = 180;
const GRID_TILE_M = 500;

/**
 * NED 相对位移 -> Three.js Y-up 世界坐标：[E, -D, -N]。
 * 物理核始终保持纯 NED/FRD，仅在渲染同步层执行此正交坐标映射。
 */
export function nedDeltaToThree(
  dn: number,
  de: number,
  dd: number,
  out: THREE.Vector3
): THREE.Vector3 {
  return out.set(de, -dd, -dn);
}

/**
 * 标量在前 FRD->NED 四元数 [q0, q1, q2, q3] -> Three.js (x, y, z, w) 四元数。
 * 由正交矩阵 T ([E,-D,-N], det=+1) 相似变换导出：q_three = (q2, -q3, -q1, q0)。
 */
export function nedQuatToThree(
  q0: number,
  q1: number,
  q2: number,
  q3: number,
  out: THREE.Quaternion
): THREE.Quaternion {
  return out.set(q2, -q3, -q1, q0).normalize();
}

function createFighterRig(kind: AirframeKind): FighterRig {
  const root = new THREE.Group();

  const bodyColor =
    kind === 'f16' ? 0x7a8899 : kind === 'fa18_harv' ? 0xdde4ec : 0x5c7388;
  const accentColor =
    kind === 'f16' ? 0x3b4859 : kind === 'fa18_harv' ? 0x1e5aa8 : 0x2f4356;
  const trimColor =
    kind === 'fa18_harv' ? 0xd9483b : kind === 'su35' ? 0x8da6bc : 0x9aa9ba;

  const fuselageMat = new THREE.MeshStandardMaterial({
    color: bodyColor,
    metalness: 0.42,
    roughness: 0.38
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: accentColor,
    metalness: 0.35,
    roughness: 0.48
  });
  const trimMat = new THREE.MeshStandardMaterial({
    color: trimColor,
    metalness: 0.3,
    roughness: 0.42
  });
  const canopyMat = new THREE.MeshStandardMaterial({
    color: 0x1a334d,
    emissive: 0x0a1c2e,
    metalness: 0.85,
    roughness: 0.12,
    transparent: true,
    opacity: 0.86
  });
  const metalMat = new THREE.MeshStandardMaterial({
    color: 0x242a32,
    metalness: 0.82,
    roughness: 0.25
  });
  const controlSurfMat = new THREE.MeshStandardMaterial({
    color: 0xc2cedb,
    metalness: 0.3,
    roughness: 0.4
  });

  const scale = kind === 'su35' ? 1.32 : kind === 'fa18_harv' ? 1.12 : 1.0;

  // 主机身（沿 -Z 指向机头）
  const bodyGeo = new THREE.CylinderGeometry(0.58 * scale, 0.72 * scale, 9.2 * scale, 14);
  bodyGeo.rotateX(Math.PI / 2);
  const bodyMesh = new THREE.Mesh(bodyGeo, fuselageMat);
  bodyMesh.position.set(0, 0, 0.3 * scale);
  root.add(bodyMesh);

  // 机头雷达罩（-Z 方向）
  const noseGeo = new THREE.ConeGeometry(0.58 * scale, 3.6 * scale, 14);
  noseGeo.rotateX(-Math.PI / 2);
  const noseMesh = new THREE.Mesh(noseGeo, accentMat);
  noseMesh.position.set(0, -0.04 * scale, -6.1 * scale);
  root.add(noseMesh);

  // 座舱气泡盖
  const canopyGeo = new THREE.CapsuleGeometry(0.42 * scale, 1.9 * scale, 6, 12);
  canopyGeo.rotateX(Math.PI / 2);
  const canopy = new THREE.Mesh(canopyGeo, canopyMat);
  canopy.position.set(0, 0.56 * scale, -2.5 * scale);
  root.add(canopy);

  // 进气道
  const intakeGeo = new THREE.BoxGeometry(1.1 * scale, 0.52 * scale, 2.4 * scale);
  const intake = new THREE.Mesh(intakeGeo, accentMat);
  intake.position.set(0, -0.58 * scale, -1.6 * scale);
  root.add(intake);

  // 主翼（后掠三角翼）
  const wingSpan = (kind === 'su35' ? 14.7 : kind === 'fa18_harv' ? 11.4 : 9.2);
  const halfSpan = wingSpan * 0.5;
  const wingShape = new THREE.Shape();
  wingShape.moveTo(0.55 * scale, -2.1 * scale);
  wingShape.lineTo(halfSpan, 1.2 * scale);
  wingShape.lineTo(halfSpan, 2.15 * scale);
  wingShape.lineTo(0.55 * scale, 2.35 * scale);
  wingShape.closePath();

  const extrudeOpts: THREE.ExtrudeGeometryOptions = {
    depth: 0.14 * scale,
    bevelEnabled: false
  };
  const rightWingGeo = new THREE.ExtrudeGeometry(wingShape, extrudeOpts);
  rightWingGeo.rotateX(Math.PI / 2);
  const rightWing = new THREE.Mesh(rightWingGeo, fuselageMat);
  rightWing.position.set(0, 0.04 * scale, 0);
  root.add(rightWing);

  const leftWing = rightWing.clone();
  leftWing.scale.x = -1;
  root.add(leftWing);

  // 边条翼（LERX）
  const lerxGeo = new THREE.BoxGeometry(1.9 * scale, 0.08 * scale, 3.0 * scale);
  const lerx = new THREE.Mesh(lerxGeo, trimMat);
  lerx.position.set(0, 0.08 * scale, -2.3 * scale);
  root.add(lerx);

  // 左右副翼（铰链沿 +X）
  const ailWidth = halfSpan * 0.42;
  const ailGeo = new THREE.BoxGeometry(ailWidth, 0.09 * scale, 0.52 * scale);
  ailGeo.translate(0, 0, 0.26 * scale);

  const rightAileron = new THREE.Group();
  rightAileron.position.set(halfSpan * 0.62, 0.0, 2.05 * scale);
  rightAileron.add(new THREE.Mesh(ailGeo, controlSurfMat));
  root.add(rightAileron);

  const leftAileron = new THREE.Group();
  leftAileron.position.set(-halfSpan * 0.62, 0.0, 2.05 * scale);
  leftAileron.add(new THREE.Mesh(ailGeo, controlSurfMat));
  root.add(leftAileron);

  // 左右全动平尾 / 升降舵
  const tailSpan = 2.4 * scale;
  const tailGeo = new THREE.BoxGeometry(tailSpan, 0.1 * scale, 1.35 * scale);
  tailGeo.translate(tailSpan * 0.5, 0, 0.35 * scale);

  const rightElevator = new THREE.Group();
  rightElevator.position.set(0.65 * scale, -0.06 * scale, 4.1 * scale);
  rightElevator.add(new THREE.Mesh(tailGeo, controlSurfMat));
  root.add(rightElevator);

  const leftTailGeo = new THREE.BoxGeometry(tailSpan, 0.1 * scale, 1.35 * scale);
  leftTailGeo.translate(-tailSpan * 0.5, 0, 0.35 * scale);
  const leftElevator = new THREE.Group();
  leftElevator.position.set(-0.65 * scale, -0.06 * scale, 4.1 * scale);
  leftElevator.add(new THREE.Mesh(leftTailGeo, controlSurfMat));
  root.add(leftElevator);

  // 垂尾与方向舵（F-16 单垂尾，F/A-18 HARV 与 Su-35 双垂尾）
  const rudders: THREE.Group[] = [];
  const finPositions =
    kind === 'f16'
      ? [{ x: 0, tiltZ: 0 }]
      : kind === 'fa18_harv'
        ? [
            { x: -1.05 * scale, tiltZ: 0.34 },
            { x: 1.05 * scale, tiltZ: -0.34 }
          ]
        : [
            { x: -1.45 * scale, tiltZ: 0.08 },
            { x: 1.45 * scale, tiltZ: -0.08 }
          ];

  for (const fp of finPositions) {
    const finGroup = new THREE.Group();
    finGroup.position.set(fp.x, 0.35 * scale, 3.8 * scale);
    finGroup.rotation.z = fp.tiltZ;

    const finGeo = new THREE.BoxGeometry(0.11 * scale, 2.35 * scale, 1.65 * scale);
    const finMesh = new THREE.Mesh(finGeo, trimMat);
    finMesh.position.set(0, 1.15 * scale, 0);
    finGroup.add(finMesh);

    const rudderPivot = new THREE.Group();
    rudderPivot.position.set(0, 1.15 * scale, 0.82 * scale);
    const rudderGeo = new THREE.BoxGeometry(0.09 * scale, 2.1 * scale, 0.55 * scale);
    rudderGeo.translate(0, 0, 0.275 * scale);
    rudderPivot.add(new THREE.Mesh(rudderGeo, controlSurfMat));
    finGroup.add(rudderPivot);
    rudders.push(rudderPivot);

    root.add(finGroup);
  }

  // 多轴矢量喷口与加力尾焰
  const nozzles: NozzleRig[] = [];
  const nozzleDefs =
    kind === 'f16'
      ? [{ x: 0, y: -0.04, z: 4.9 * scale, cantRoll: 0 }]
      : kind === 'fa18_harv'
        ? [
            { x: -0.68, y: -0.05, z: 5.1 * scale, cantRoll: 0 },
            { x: 0.68, y: -0.05, z: 5.1 * scale, cantRoll: 0 }
          ]
        : [
            { x: -1.15, y: -0.08, z: 5.6 * scale, cantRoll: (32 * Math.PI) / 180 },
            { x: 1.15, y: -0.08, z: 5.6 * scale, cantRoll: (-32 * Math.PI) / 180 }
          ];

  const flameMat = new THREE.MeshBasicMaterial({
    color: 0xff8a2b,
    transparent: true,
    opacity: 0.82,
    depthWrite: false
  });

  for (const nd of nozzleDefs) {
    const mount = new THREE.Group();
    mount.position.set(nd.x, nd.y, nd.z);
    // Su-35 双喷口外倾 32° 安装滚转角
    mount.rotation.z = nd.cantRoll;
    root.add(mount);

    const pivot = new THREE.Group();
    mount.add(pivot);

    const nozzleGeo = new THREE.CylinderGeometry(0.42 * scale, 0.56 * scale, 1.15 * scale, 14, 1, false);
    nozzleGeo.rotateX(Math.PI / 2);
    nozzleGeo.translate(0, 0, 0.52 * scale);
    const nozzleMesh = new THREE.Mesh(nozzleGeo, metalMat);
    pivot.add(nozzleMesh);

    // HARV 三偏流片外观特征
    if (kind === 'fa18_harv') {
      const paddleGeo = new THREE.BoxGeometry(0.32, 0.08, 0.55);
      for (let p = 0; p < 3; p++) {
        const ang = (p * 2 * Math.PI) / 3;
        const paddle = new THREE.Mesh(paddleGeo, trimMat);
        paddle.position.set(Math.sin(ang) * 0.56, Math.cos(ang) * 0.56, 1.05 * scale);
        paddle.rotation.z = -ang;
        pivot.add(paddle);
      }
    }

    // 喷口尾焰锥（向 +Z 喷出）
    const flameGeo = new THREE.ConeGeometry(0.36 * scale, 3.6 * scale, 12);
    flameGeo.rotateX(Math.PI / 2);
    flameGeo.translate(0, 0, 2.8 * scale);
    const flame = new THREE.Mesh(flameGeo, flameMat.clone());
    pivot.add(flame);

    nozzles.push({ pivot, flame, cantRollRad: nd.cantRoll });
  }

  // 起落架支柱与轮胎（展开/收起可控）
  const gearGroup = new THREE.Group();
  const strutMat = new THREE.MeshStandardMaterial({ color: 0xb8c2cc, metalness: 0.7, roughness: 0.3 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x16191e, roughness: 0.9 });
  const strutDefs = [
    { x: 0, z: -3.6 * scale, len: 1.55 * scale },
    { x: -1.25 * scale, z: 0.65 * scale, len: 1.55 * scale },
    { x: 1.25 * scale, z: 0.65 * scale, len: 1.55 * scale }
  ];
  for (const s of strutDefs) {
    const legGeo = new THREE.CylinderGeometry(0.08, 0.08, s.len, 8);
    const leg = new THREE.Mesh(legGeo, strutMat);
    leg.position.set(s.x, -0.45 * scale - s.len * 0.5, s.z);
    gearGroup.add(leg);

    const wheelGeo = new THREE.CylinderGeometry(0.28, 0.28, 0.2, 12);
    wheelGeo.rotateZ(Math.PI / 2);
    const wheel = new THREE.Mesh(wheelGeo, tireMat);
    wheel.position.set(s.x, -0.45 * scale - s.len, s.z);
    gearGroup.add(wheel);
  }
  root.add(gearGroup);

  const hardpointAnchors =
    kind === 'f16'
      ? [
          new THREE.Vector3(-4.57, -0.05, 0.6),
          new THREE.Vector3(4.57, -0.05, 0.6)
        ]
      : kind === 'su35'
        ? [
            new THREE.Vector3(-4.8, -0.35, 0.8),
            new THREE.Vector3(4.8, -0.35, 0.8)
          ]
        : [];

  return {
    root,
    kind,
    leftElevator,
    rightElevator,
    leftAileron,
    rightAileron,
    rudders,
    nozzles,
    gearGroup,
    hardpointAnchors
  };
}

function createVehicleRig(scene: THREE.Scene, isMrGlide: boolean): VehicleRig {
  const root = new THREE.Group();
  const len = isMrGlide ? 3.5 : 2.85;
  const rad = isMrGlide ? 0.11 : 0.085;

  const bodyMat = new THREE.MeshStandardMaterial({
    color: 0xeaf0f6,
    metalness: 0.35,
    roughness: 0.35
  });
  const noseMat = new THREE.MeshStandardMaterial({
    color: isMrGlide ? 0x3b82f6 : 0xf59e0b,
    metalness: 0.4,
    roughness: 0.3
  });
  const finMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    metalness: 0.5,
    roughness: 0.4
  });

  const cyl = new THREE.CylinderGeometry(rad, rad, len, 10);
  cyl.rotateX(Math.PI / 2);
  root.add(new THREE.Mesh(cyl, bodyMat));

  const nose = new THREE.ConeGeometry(rad, 0.55, 10);
  nose.rotateX(-Math.PI / 2);
  const noseMesh = new THREE.Mesh(nose, noseMat);
  noseMesh.position.set(0, 0, -len * 0.5 - 0.27);
  root.add(noseMesh);

  // 十字尾舵
  const fins: THREE.Group[] = [];
  const finGeo = new THREE.BoxGeometry(0.03, 0.34, 0.36);
  for (let i = 0; i < 4; i++) {
    const finHolder = new THREE.Group();
    finHolder.position.set(0, 0, len * 0.44);
    finHolder.rotation.z = (i * Math.PI) / 2 + Math.PI / 4;
    const mesh = new THREE.Mesh(finGeo, finMat);
    mesh.position.set(0, 0.2, 0);
    finHolder.add(mesh);
    root.add(finHolder);
    fins.push(finHolder);
  }

  // 固体火箭尾焰
  const flameGeo = new THREE.ConeGeometry(rad * 1.9, 2.8, 10);
  flameGeo.rotateX(Math.PI / 2);
  flameGeo.translate(0, 0, len * 0.5 + 1.4);
  const flame = new THREE.Mesh(
    flameGeo,
    new THREE.MeshBasicMaterial({
      color: 0xffc857,
      transparent: true,
      opacity: 0.9,
      depthWrite: false
    })
  );
  flame.visible = false;
  root.add(flame);

  scene.add(root);

  // 浮动原点弹道尾迹
  const trailPositions = new Float32Array(VEHICLE_TRAIL_POINTS * 3);
  const trailGeo = new THREE.BufferGeometry();
  const trailPosAttr = new THREE.BufferAttribute(trailPositions, 3);
  trailGeo.setAttribute('position', trailPosAttr);
  trailGeo.setDrawRange(0, 0);

  const trailLine = new THREE.Line(
    trailGeo,
    new THREE.LineBasicMaterial({
      color: isMrGlide ? 0x38bdf8 : 0xfbbf24,
      transparent: true,
      opacity: 0.85
    })
  );
  trailLine.frustumCulled = false;
  scene.add(trailLine);

  return {
    root,
    flame,
    fins,
    trailLine,
    trailNed: new Float64Array(VEHICLE_TRAIL_POINTS * 3),
    trailPosAttr,
    trailCount: 0,
    trailHead: 0,
    lastTrailN: Number.NaN,
    lastTrailE: Number.NaN,
    lastTrailD: Number.NaN
  };
}

function createRunwayGroup(): THREE.Group {
  const group = new THREE.Group();

  // 跑道沥青主道（长 3200m 沿 -Z 正北延伸，宽 54m 沿 X 东西向）
  const runwayLen = 3200;
  const runwayWidth = 54;
  const asphaltGeo = new THREE.PlaneGeometry(runwayWidth, runwayLen);
  asphaltGeo.rotateX(-Math.PI / 2);
  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x262d36,
    roughness: 0.92,
    metalness: 0.05
  });
  const asphalt = new THREE.Mesh(asphaltGeo, asphaltMat);
  asphalt.position.set(0, 0.04, -runwayLen * 0.45);
  group.add(asphalt);

  // 跑道中心虚线
  const markMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0 });
  const dashGeo = new THREE.PlaneGeometry(1.4, 34);
  dashGeo.rotateX(-Math.PI / 2);
  for (let z = 120; z >= -runwayLen * 0.9; z -= 68) {
    const dash = new THREE.Mesh(dashGeo, markMat);
    dash.position.set(0, 0.08, z);
    group.add(dash);
  }

  // 两侧边缘标线
  const edgeGeo = new THREE.PlaneGeometry(0.9, runwayLen);
  edgeGeo.rotateX(-Math.PI / 2);
  for (const side of [-1, 1]) {
    const edge = new THREE.Mesh(edgeGeo, markMat);
    edge.position.set(side * (runwayWidth * 0.46), 0.08, -runwayLen * 0.45);
    group.add(edge);
  }

  // 入口斑马线
  const threshGeo = new THREE.PlaneGeometry(2.2, 24);
  threshGeo.rotateX(-Math.PI / 2);
  for (let i = -4; i <= 4; i++) {
    if (i === 0) continue;
    const bar = new THREE.Mesh(threshGeo, markMat);
    bar.position.set(i * 4.5, 0.09, 130);
    group.add(bar);
  }

  return group;
}

function createTargetMarker(): THREE.Group {
  const g = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.OctahedronGeometry(10, 0),
    new THREE.MeshStandardMaterial({
      color: 0xf43f5e,
      emissive: 0x881337,
      roughness: 0.3,
      metalness: 0.5
    })
  );
  g.add(body);

  const ring = new THREE.Mesh(
    new THREE.RingGeometry(15, 18, 24),
    new THREE.MeshBasicMaterial({ color: 0xfb7185, side: THREE.DoubleSide })
  );
  ring.rotation.x = Math.PI / 2;
  g.add(ring);
  return g;
}

/**
 * 浮动原点 Three.js 3D 视景同步层：
 * - 以当前焦点实体（战机或追踪验证弹）为原点动态平移跑道、地平线网格与航迹顶点；
 * - 严格保持物理核纯 NED/FRD，仅在同步层做 [E, -D, -N] 与四元数正交转换；
 * - 支持追尾 / 座舱 / 自由轨道 / 弹体跟踪四视角平滑切换。
 */
export class FlightScene {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer | null;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;

  private readonly groundPlane: THREE.Mesh;
  private readonly gridHelper: THREE.GridHelper;
  private readonly runwayGroup: THREE.Group;

  private fighterRig: FighterRig | null = null;
  private vehicleRigs: VehicleRig[] = [];
  private targetMarkers: THREE.Group[] = [];
  private currentMeta: ScenarioRuntimeMeta | null = null;

  // 战机浮动原点航迹
  private readonly fighterTrailNed = new Float64Array(FIGHTER_TRAIL_POINTS * 3);
  private readonly fighterTrailAttr: THREE.BufferAttribute;
  private readonly fighterTrailLine: THREE.Line;
  private fighterTrailCount = 0;
  private fighterTrailHead = 0;
  private lastFighterTrailN = Number.NaN;
  private lastFighterTrailE = Number.NaN;
  private lastFighterTrailD = Number.NaN;

  // 相机状态与自由轨道交互
  private cameraMode: CameraMode = 'chase';
  private orbitYaw = 0.48;
  private orbitPitch = 0.24;
  private orbitDistance = 26;
  private chaseDistance = 22;
  private pointerDown = false;
  private lastPointerX = 0;
  private lastPointerY = 0;

  // 预分配热路径临时对象（零 GC）
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpCamTarget = new THREE.Vector3();
  private readonly tmpCamUp = new THREE.Vector3(0, 1, 0);
  private readonly smoothCamOffset = new THREE.Vector3(0, 5.5, 22);

  private readonly onPointerDownBound: (e: PointerEvent) => void;
  private readonly onPointerMoveBound: (e: PointerEvent) => void;
  private readonly onPointerUpBound: () => void;
  private readonly onWheelBound: (e: WheelEvent) => void;

  constructor(container: HTMLElement) {
    this.container = container;

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      const canvas = document.createElement('canvas');
      const glOpts: WebGLContextAttributes = {
        antialias: false,
        alpha: false,
        powerPreference: 'high-performance'
      };
      const gl = canvas.getContext('webgl2', glOpts) ?? canvas.getContext('webgl', glOpts);
      if (gl) {
        renderer = new THREE.WebGLRenderer({
          canvas,
          context: gl,
          antialias: false,
          powerPreference: 'high-performance',
          alpha: false
        });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
        renderer.setSize(container.clientWidth || 1280, container.clientHeight || 720, false);
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.1;
        renderer.domElement.style.width = '100%';
        renderer.domElement.style.height = '100%';
        renderer.domElement.style.display = 'block';
        renderer.domElement.addEventListener('webglcontextlost', (ev) => {
          ev.preventDefault();
          if (renderer) {
            renderer.domElement.style.display = 'none';
          }
        });
        renderer.domElement.addEventListener('webglcontextrestored', () => {
          if (renderer) {
            renderer.domElement.style.display = 'block';
          }
        });
        container.appendChild(renderer.domElement);
      }
    } catch {
      renderer = null;
    }
    this.renderer = renderer;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1726);
    this.scene.fog = new THREE.FogExp2(0x13263d, 0.000042);

    this.camera = new THREE.PerspectiveCamera(
      56,
      (container.clientWidth || 1280) / Math.max(1, container.clientHeight || 720),
      0.25,
      65000
    );

    // 灯光：冷调天空半球光 + 清晰太阳平行光
    const hemi = new THREE.HemisphereLight(0x9bd0ff, 0x1c2b24, 0.95);
    this.scene.add(hemi);

    const sun = new THREE.DirectionalLight(0xfff4e0, 1.45);
    sun.position.set(160, 260, 120);
    this.scene.add(sun);

    const rim = new THREE.DirectionalLight(0x5ea9ff, 0.45);
    rim.position.set(-140, 60, -180);
    this.scene.add(rim);

    // 地表与浮动原点网格
    const groundGeo = new THREE.PlaneGeometry(120000, 120000);
    groundGeo.rotateX(-Math.PI / 2);
    const groundMat = new THREE.MeshStandardMaterial({
      color: 0x10202e,
      roughness: 0.96,
      metalness: 0.04
    });
    this.groundPlane = new THREE.Mesh(groundGeo, groundMat);
    this.scene.add(this.groundPlane);

    this.gridHelper = new THREE.GridHelper(24000, 48, 0x265878, 0x18344a);
    this.scene.add(this.gridHelper);

    this.runwayGroup = createRunwayGroup();
    this.scene.add(this.runwayGroup);

    // 战机浮动原点航迹
    const fTrailPositions = new Float32Array(FIGHTER_TRAIL_POINTS * 3);
    const fTrailGeo = new THREE.BufferGeometry();
    this.fighterTrailAttr = new THREE.BufferAttribute(fTrailPositions, 3);
    fTrailGeo.setAttribute('position', this.fighterTrailAttr);
    fTrailGeo.setDrawRange(0, 0);
    this.fighterTrailLine = new THREE.Line(
      fTrailGeo,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.72 })
    );
    this.fighterTrailLine.frustumCulled = false;
    this.scene.add(this.fighterTrailLine);

    // 靶机标记
    for (let i = 0; i < MAX_TELEMETRY_TARGETS; i++) {
      const m = createTargetMarker();
      m.visible = false;
      this.scene.add(m);
      this.targetMarkers.push(m);
    }

    // 指针轨道控制事件
    this.onPointerDownBound = (e: PointerEvent) => {
      if (e.button !== 0) return;
      this.pointerDown = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    };
    this.onPointerMoveBound = (e: PointerEvent) => {
      if (!this.pointerDown) return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.orbitYaw -= dx * 0.007;
      this.orbitPitch = Math.max(-1.25, Math.min(1.25, this.orbitPitch + dy * 0.006));
    };
    this.onPointerUpBound = () => {
      this.pointerDown = false;
    };
    this.onWheelBound = (e: WheelEvent) => {
      const factor = 1 + Math.sign(e.deltaY) * 0.1;
      if (this.cameraMode === 'orbit') {
        this.orbitDistance = Math.max(10, Math.min(180, this.orbitDistance * factor));
      } else if (this.cameraMode === 'chase') {
        this.chaseDistance = Math.max(12, Math.min(90, this.chaseDistance * factor));
      }
    };

    const el = this.renderer?.domElement ?? container;
    el.addEventListener('pointerdown', this.onPointerDownBound);
    window.addEventListener('pointermove', this.onPointerMoveBound);
    window.addEventListener('pointerup', this.onPointerUpBound);
    el.addEventListener('wheel', this.onWheelBound, { passive: true });
  }

  public setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
  }

  public getCameraMode(): CameraMode {
    return this.cameraMode;
  }

  public configureScenario(meta: ScenarioRuntimeMeta): void {
    this.currentMeta = meta;

    if (this.fighterRig) {
      this.scene.remove(this.fighterRig.root);
      this.fighterRig = null;
    }
    for (const vr of this.vehicleRigs) {
      this.scene.remove(vr.root);
      this.scene.remove(vr.trailLine);
    }
    this.vehicleRigs = [];

    this.fighterRig = createFighterRig(meta.airframeKind);
    this.scene.add(this.fighterRig.root);

    for (let i = 0; i < Math.min(meta.vehicleKinds.length, MAX_TELEMETRY_VEHICLES); i++) {
      const isMr = meta.vehicleKinds[i] === 'mr_glide';
      this.vehicleRigs.push(createVehicleRig(this.scene, isMr));
    }

    this.clearTrails();
  }

  public clearTrails(): void {
    this.fighterTrailCount = 0;
    this.fighterTrailHead = 0;
    this.lastFighterTrailN = Number.NaN;
    this.fighterTrailLine.geometry.setDrawRange(0, 0);
    for (const vr of this.vehicleRigs) {
      vr.trailCount = 0;
      vr.trailHead = 0;
      vr.lastTrailN = Number.NaN;
      vr.trailLine.geometry.setDrawRange(0, 0);
    }
  }

  public resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize(width, height, false);
  }

  public syncAndRender(frame: Float64Array | null): void {
    if (!this.renderer) return;
    if (!frame || !this.fighterRig) {
      this.renderer.render(this.scene, this.camera);
      return;
    }

    const fN = frame[TF_F_POS_N]!;
    const fE = frame[TF_F_POS_E]!;
    const fD = frame[TF_F_POS_D]!;
    const vCount = Math.min(Math.round(frame[TF_VEHICLE_COUNT]!), this.vehicleRigs.length);

    // 确定浮动原点参考实体（弹体跟踪视角下以已发射的验证弹为浮动原点）
    let activeVehicleIdx = -1;
    if (this.cameraMode === 'missile') {
      for (let i = vCount - 1; i >= 0; i--) {
        const flags = Math.round(frame[TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE + V_OFF_FLAGS]!);
        if ((flags & V_FLAG_MOUNTED) === 0) {
          activeVehicleIdx = i;
          break;
        }
      }
    }

    let originN = fN;
    let originE = fE;
    let originD = fD;
    if (activeVehicleIdx >= 0) {
      const base = TF_VEHICLES_OFFSET + activeVehicleIdx * VEHICLE_BLOCK_STRIDE;
      originN = frame[base + V_OFF_POS_N]!;
      originE = frame[base + V_OFF_POS_E]!;
      originD = frame[base + V_OFF_POS_D]!;
    }

    // 1. 浮动原点平移地表、无限网格与跑道（所有顶点保持在原点附近消除 Float32 抖动）
    const groundY = originD; // ground D = 0 -> relative dD = -originD -> Y = -dD = originD
    this.groundPlane.position.set(0, groundY - 0.12, 0);
    const gridOffX = -(((originE % GRID_TILE_M) + GRID_TILE_M) % GRID_TILE_M);
    const gridOffZ = (((originN % GRID_TILE_M) + GRID_TILE_M) % GRID_TILE_M);
    this.gridHelper.position.set(gridOffX, groundY + 0.02, gridOffZ);
    this.runwayGroup.position.set(-originE, groundY, originN);

    // 天空色随高度微妙加深
    const altKm = Math.max(0, -originD / 1000);
    const skyMix = Math.min(1, altKm / 14);
    (this.scene.background as THREE.Color).setRGB(
      0.043 + (1 - skyMix) * 0.075,
      0.09 + (1 - skyMix) * 0.135,
      0.165 + (1 - skyMix) * 0.165
    );

    // 2. 同步战机位姿、气动舵面、矢量喷口、尾焰与起落架
    const rig = this.fighterRig;
    nedDeltaToThree(fN - originN, fE - originE, fD - originD, rig.root.position);
    nedQuatToThree(frame[TF_F_Q0]!, frame[TF_F_Q1]!, frame[TF_F_Q2]!, frame[TF_F_Q3]!, rig.root.quaternion);

    const dE = frame[TF_F_DELTA_E]!;
    const dA = frame[TF_F_DELTA_A]!;
    const dR = frame[TF_F_DELTA_R]!;
    rig.leftElevator.rotation.x = dE;
    rig.rightElevator.rotation.x = dE;
    rig.rightAileron.rotation.x = -dA;
    rig.leftAileron.rotation.x = dA;
    for (let i = 0; i < rig.rudders.length; i++) {
      rig.rudders[i]!.rotation.y = -dR;
    }

    const nozzleCount = Math.round(frame[TF_F_NOZZLE_COUNT]!);
    const n0 = frame[TF_F_NOZZLE_0]!;
    const n1 = frame[TF_F_NOZZLE_1]!;
    const n2 = frame[TF_F_NOZZLE_2]!;
    const n3 = frame[TF_F_NOZZLE_3]!;
    const abMask = Math.round(frame[TF_F_AB_MASK]!);
    const throttle = frame[TF_F_THROTTLE]!;
    const spool = frame[TF_F_SPOOL]!;

    for (let i = 0; i < rig.nozzles.length; i++) {
      const nz = rig.nozzles[i]!;
      if (rig.kind === 'f16' && nozzleCount >= 2) {
        nz.pivot.rotation.set(n0, -n1, 0);
      } else if (rig.kind === 'fa18_harv' && nozzleCount >= 4) {
        const pitch = i === 0 ? n0 : n2;
        const yaw = i === 0 ? n1 : n3;
        nz.pivot.rotation.set(pitch, -yaw, 0);
      } else if (rig.kind === 'su35' && nozzleCount >= 2) {
        // Su-35 双喷口绕各自外倾 32° 单平面轴偏转（父 mount 已滚转 ±32°）
        const ang = i === 0 ? n0 : n1;
        nz.pivot.rotation.set(ang, 0, 0);
      }

      const isAb = (abMask & (1 << i)) !== 0;
      const flameIntensity = Math.max(0, Math.min(1, spool * 0.65 + throttle * 0.35));
      nz.flame.visible = flameIntensity > 0.12;
      const lenScale = isAb ? 1.15 + throttle * 0.95 : 0.25 + flameIntensity * 0.55;
      const radScale = isAb ? 1.15 : 0.72;
      nz.flame.scale.set(radScale, radScale, lenScale);
      const fMat = nz.flame.material as THREE.MeshBasicMaterial;
      fMat.color.setHex(isAb ? 0x60a5fa : 0xf97316);
      fMat.opacity = isAb ? 0.9 : 0.52;
    }

    rig.gearGroup.visible = frame[TF_F_GEAR_DEPLOYED]! > 0.5;

    // 3. 记录并按浮动原点重写战机航迹
    if (
      !Number.isFinite(this.lastFighterTrailN) ||
      Math.hypot(fN - this.lastFighterTrailN, fE - this.lastFighterTrailE, fD - this.lastFighterTrailD) >= 18
    ) {
      this.lastFighterTrailN = fN;
      this.lastFighterTrailE = fE;
      this.lastFighterTrailD = fD;
      const idx = this.fighterTrailHead * 3;
      this.fighterTrailNed[idx] = fN;
      this.fighterTrailNed[idx + 1] = fE;
      this.fighterTrailNed[idx + 2] = fD;
      this.fighterTrailHead = (this.fighterTrailHead + 1) % FIGHTER_TRAIL_POINTS;
      if (this.fighterTrailCount < FIGHTER_TRAIL_POINTS) {
        this.fighterTrailCount++;
      }
    }
    this.rewriteTrailVertices(
      this.fighterTrailNed,
      this.fighterTrailHead,
      this.fighterTrailCount,
      FIGHTER_TRAIL_POINTS,
      originN,
      originE,
      originD,
      this.fighterTrailAttr,
      this.fighterTrailLine
    );

    // 4. 同步挂载与自由飞行验证弹 + 弹道尾迹
    for (let i = 0; i < vCount; i++) {
      const vr = this.vehicleRigs[i]!;
      const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
      const flags = Math.round(frame[base + V_OFF_FLAGS]!);
      const mounted = (flags & V_FLAG_MOUNTED) !== 0;
      const burning = (flags & V_FLAG_BURNING) !== 0;

      if (mounted) {
        const anchor = rig.hardpointAnchors[i];
        if (anchor) {
          this.tmpVecA.copy(anchor).applyQuaternion(rig.root.quaternion).add(rig.root.position);
          vr.root.position.copy(this.tmpVecA);
          vr.root.quaternion.copy(rig.root.quaternion);
          vr.root.visible = true;
          vr.flame.visible = false;
        } else {
          vr.root.visible = false;
        }
        vr.trailLine.geometry.setDrawRange(0, 0);
      } else {
        const vN = frame[base + V_OFF_POS_N]!;
        const vE = frame[base + V_OFF_POS_E]!;
        const vD = frame[base + V_OFF_POS_D]!;
        vr.root.visible = true;
        nedDeltaToThree(vN - originN, vE - originE, vD - originD, vr.root.position);
        nedQuatToThree(
          frame[base + V_OFF_Q0]!,
          frame[base + V_OFF_Q1]!,
          frame[base + V_OFF_Q2]!,
          frame[base + V_OFF_Q3]!,
          vr.root.quaternion
        );
        vr.flame.visible = burning;
        const finE = frame[base + V_OFF_FIN_E]!;
        const finR = frame[base + V_OFF_FIN_R]!;
        for (let f = 0; f < vr.fins.length; f++) {
          vr.fins[f]!.rotation.x = (f % 2 === 0 ? finE : finR) * 0.8;
        }

        if (
          !Number.isFinite(vr.lastTrailN) ||
          Math.hypot(vN - vr.lastTrailN, vE - vr.lastTrailE, vD - vr.lastTrailD) >= 12
        ) {
          vr.lastTrailN = vN;
          vr.lastTrailE = vE;
          vr.lastTrailD = vD;
          const idx = vr.trailHead * 3;
          vr.trailNed[idx] = vN;
          vr.trailNed[idx + 1] = vE;
          vr.trailNed[idx + 2] = vD;
          vr.trailHead = (vr.trailHead + 1) % VEHICLE_TRAIL_POINTS;
          if (vr.trailCount < VEHICLE_TRAIL_POINTS) {
            vr.trailCount++;
          }
        }
        this.rewriteTrailVertices(
          vr.trailNed,
          vr.trailHead,
          vr.trailCount,
          VEHICLE_TRAIL_POINTS,
          originN,
          originE,
          originD,
          vr.trailPosAttr,
          vr.trailLine
        );
      }
    }

    // 5. 同步空中靶机标记
    const tCount = Math.min(Math.round(frame[TF_TARGET_COUNT]!), MAX_TELEMETRY_TARGETS);
    for (let i = 0; i < MAX_TELEMETRY_TARGETS; i++) {
      const marker = this.targetMarkers[i]!;
      const base = TF_TARGETS_OFFSET + i * TARGET_BLOCK_STRIDE;
      if (i < tCount && frame[base + T_OFF_ACTIVE]! > 0.5) {
        marker.visible = true;
        nedDeltaToThree(
          frame[base + T_OFF_POS_N]! - originN,
          frame[base + T_OFF_POS_E]! - originE,
          frame[base + T_OFF_POS_D]! - originD,
          marker.position
        );
        marker.rotation.y += 0.025;
      } else {
        marker.visible = false;
      }
    }

    // 6. 更新相机（追尾 / 座舱 / 自由轨道 / 弹体跟踪）
    this.updateCamera(frame, rig, activeVehicleIdx);

    this.renderer.render(this.scene, this.camera);
  }

  private rewriteTrailVertices(
    nedRing: Float64Array,
    head: number,
    count: number,
    capacity: number,
    originN: number,
    originE: number,
    originD: number,
    attr: THREE.BufferAttribute,
    line: THREE.Line
  ): void {
    if (count < 2) {
      line.geometry.setDrawRange(0, 0);
      return;
    }
    const arr = attr.array as Float32Array;
    const start = (head - count + capacity) % capacity;
    for (let i = 0; i < count; i++) {
      const src = ((start + i) % capacity) * 3;
      const dst = i * 3;
      arr[dst] = nedRing[src + 1]! - originE;
      arr[dst + 1] = -(nedRing[src + 2]! - originD);
      arr[dst + 2] = -(nedRing[src]! - originN);
    }
    attr.needsUpdate = true;
    line.geometry.setDrawRange(0, count);
  }

  private updateCamera(frame: Float64Array, rig: FighterRig, activeVehicleIdx: number): void {
    const fPos = rig.root.position;
    const fQuat = rig.root.quaternion;

    if (this.cameraMode === 'cockpit') {
      // 座舱视角：位于座舱盖上方前方视野，机头无遮挡
      this.tmpVecA.set(0, 1.05, -2.65).applyQuaternion(fQuat).add(fPos);
      this.tmpVecB.set(0, 0.85, -80).applyQuaternion(fQuat).add(fPos);
      this.tmpCamUp.set(0, 1, 0).applyQuaternion(fQuat);
      this.camera.position.copy(this.tmpVecA);
      this.camera.up.copy(this.tmpCamUp);
      this.camera.lookAt(this.tmpVecB);
      return;
    }

    if (this.cameraMode === 'missile' && activeVehicleIdx >= 0) {
      const vr = this.vehicleRigs[activeVehicleIdx]!;
      this.tmpVecA.set(0, 2.2, 8.5).applyQuaternion(vr.root.quaternion).add(vr.root.position);
      this.camera.position.copy(this.tmpVecA);
      this.camera.up.set(0, 1, 0);
      this.camera.lookAt(vr.root.position);
      return;
    }

    if (this.cameraMode === 'orbit') {
      const dist = this.orbitDistance;
      const cosP = Math.cos(this.orbitPitch);
      this.tmpCamPos.set(
        fPos.x + dist * cosP * Math.sin(this.orbitYaw),
        fPos.y + dist * Math.sin(this.orbitPitch),
        fPos.z + dist * cosP * Math.cos(this.orbitYaw)
      );
      this.camera.position.copy(this.tmpCamPos);
      this.camera.up.set(0, 1, 0);
      this.camera.lookAt(fPos);
      return;
    }

    // 追尾视角（默认）：沿速度方向/机尾平滑追随，保证地平线稳定
    const vN = frame[TF_F_VEL_N]!;
    const vE = frame[TF_F_VEL_E]!;
    const vD = frame[TF_F_VEL_D]!;
    const speed = Math.hypot(vN, vE, vD);

    if (speed > 20) {
      nedDeltaToThree(vN, vE, vD, this.tmpVecA).normalize();
      this.tmpVecB.copy(this.tmpVecA).multiplyScalar(-this.chaseDistance);
      this.tmpVecB.y += this.chaseDistance * 0.24;
    } else {
      this.tmpVecB.set(0, this.chaseDistance * 0.25, this.chaseDistance).applyQuaternion(fQuat);
    }

    this.smoothCamOffset.lerp(this.tmpVecB, 0.14);
    this.tmpCamPos.copy(fPos).add(this.smoothCamOffset);
    // 防止相机穿入跑道下方
    const minCamY = this.groundPlane.position.y + 1.4;
    if (this.tmpCamPos.y < minCamY) {
      this.tmpCamPos.y = minCamY;
    }
    this.camera.position.copy(this.tmpCamPos);
    this.camera.up.set(0, 1, 0);
    this.tmpCamTarget.copy(fPos);
    this.tmpCamTarget.y += 0.9;
    this.camera.lookAt(this.tmpCamTarget);
  }

  public getCurrentMeta(): ScenarioRuntimeMeta | null {
    return this.currentMeta;
  }

  public dispose(): void {
    const el = this.renderer?.domElement ?? this.container;
    el.removeEventListener('pointerdown', this.onPointerDownBound);
    window.removeEventListener('pointermove', this.onPointerMoveBound);
    window.removeEventListener('pointerup', this.onPointerUpBound);
    el.removeEventListener('wheel', this.onWheelBound);
    if (this.renderer) {
      this.renderer.dispose();
      if (this.renderer.domElement.parentElement === this.container) {
        this.container.removeChild(this.renderer.domElement);
      }
    }
  }
}
