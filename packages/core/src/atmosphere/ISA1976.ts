/**
 * U.S. Standard Atmosphere 1976 (ISA 1976) 大气模型与可配置平地球重力模型。
 *
 * 规范要点：
 * - 输入几何高度 h (m)，先换算位势高度 H = (R_e * h) / (R_e + h)，其中 R_e = 6356766 m。
 * - 支持 0 ~ 86 km 几何高度内的全部 7 个标准大气分层，输出 T (K)、p (Pa)、rho (kg/m^3)、
 *   a = sqrt(gamma * R * T) (m/s)、动态粘度 mu (Pa*s) 及重力加速度 g (m/s^2)。
 * - 提供原地写入接口，热路径零堆分配。
 */

export const ISA_EARTH_RADIUS_M = 6356766.0;
export const ISA_G0 = 9.80665;
export const ISA_R_AIR = 287.052874247; // R* / M0 = 8314.32 / 28.9644 J/(kg*K)
export const ISA_GAMMA = 1.4;
export const ISA_P0 = 101325.0;
export const ISA_T0 = 288.15;
export const ISA_RHO0 = ISA_P0 / (ISA_R_AIR * ISA_T0);

export type GravityMode = 'inverse_square' | 'constant' | 'zero';

export interface AtmosphereSample {
  /** 几何高度 h (m) */
  geometricAltitudeM: number;
  /** 位势高度 H (m) */
  geopotentialAltitudeM: number;
  /** 静温 T (K) */
  temperatureK: number;
  /** 静压 p (Pa) */
  pressurePa: number;
  /** 密度 rho (kg/m^3) */
  densityKgM3: number;
  /** 声速 a (m/s) */
  speedOfSoundMS: number;
  /** 动力粘度 mu (Pa*s) */
  dynamicViscosityPaS: number;
  /** 当地重力加速度 g (m/s^2) */
  gravityMS2: number;
}

interface IsaLayer {
  readonly hBase: number;
  readonly tBase: number;
  readonly lapse: number;
  readonly pBase: number;
}

const LAYER_SPEC: ReadonlyArray<readonly [number, number, number]> = [
  [0, 288.15, -0.0065],
  [11000, 216.65, 0.0],
  [20000, 216.65, 0.001],
  [32000, 228.65, 0.0028],
  [47000, 270.65, 0.0],
  [51000, 270.65, -0.0028],
  [71000, 214.65, -0.002]
];

const ISA_MAX_GEOPOTENTIAL_M = 84852.0; // ~86 km geometric altitude

function buildLayers(): readonly IsaLayer[] {
  const layers: IsaLayer[] = [];
  let pCurrent = ISA_P0;
  for (let i = 0; i < LAYER_SPEC.length; i++) {
    const [hBase, tBase, lapse] = LAYER_SPEC[i]!;
    if (i > 0) {
      const prev = layers[i - 1]!;
      const dh = hBase - prev.hBase;
      if (Math.abs(prev.lapse) < 1e-12) {
        pCurrent = prev.pBase * Math.exp((-ISA_G0 * dh) / (ISA_R_AIR * prev.tBase));
      } else {
        const tTop = prev.tBase + prev.lapse * dh;
        pCurrent = prev.pBase * Math.pow(tTop / prev.tBase, -ISA_G0 / (ISA_R_AIR * prev.lapse));
      }
    }
    layers.push({ hBase, tBase, lapse, pBase: pCurrent });
  }
  return layers;
}

const ISA_LAYERS = buildLayers();

export function createAtmosphereSample(): AtmosphereSample {
  return {
    geometricAltitudeM: 0,
    geopotentialAltitudeM: 0,
    temperatureK: ISA_T0,
    pressurePa: ISA_P0,
    densityKgM3: ISA_RHO0,
    speedOfSoundMS: Math.sqrt(ISA_GAMMA * ISA_R_AIR * ISA_T0),
    dynamicViscosityPaS: 1.7894e-5,
    gravityMS2: ISA_G0
  };
}

/**
 * 几何高度 h (m) 换算为位势高度 H (m)。
 */
export function geometricToGeopotential(geometricAltitudeM: number): number {
  const h = geometricAltitudeM < -5000 ? -5000 : geometricAltitudeM;
  return (ISA_EARTH_RADIUS_M * h) / (ISA_EARTH_RADIUS_M + h);
}

/**
 * 按重力模式计算高度 h 处重力加速度 g(h) (m/s^2)。
 */
export function evaluateGravity(
  geometricAltitudeM: number,
  mode: GravityMode = 'inverse_square'
): number {
  if (mode === 'zero') return 0;
  if (mode === 'constant') return ISA_G0;
  const ratio = ISA_EARTH_RADIUS_M / (ISA_EARTH_RADIUS_M + geometricAltitudeM);
  return ISA_G0 * ratio * ratio;
}

/**
 * 原地计算 ISA 1976 标准大气属性（零堆分配）。
 */
export function evaluateISA1976(
  geometricAltitudeM: number,
  out: AtmosphereSample,
  gravityMode: GravityMode = 'inverse_square'
): AtmosphereSample {
  const Hraw = geometricToGeopotential(geometricAltitudeM);
  const H = Hraw > ISA_MAX_GEOPOTENTIAL_M ? ISA_MAX_GEOPOTENTIAL_M : Hraw;

  let layerIdx = 0;
  for (let i = ISA_LAYERS.length - 1; i >= 0; i--) {
    if (H >= ISA_LAYERS[i]!.hBase) {
      layerIdx = i;
      break;
    }
  }
  const layer = ISA_LAYERS[layerIdx]!;
  const dh = H - layer.hBase;

  let T: number;
  let p: number;
  if (Math.abs(layer.lapse) < 1e-12) {
    T = layer.tBase;
    p = layer.pBase * Math.exp((-ISA_G0 * dh) / (ISA_R_AIR * layer.tBase));
  } else {
    T = layer.tBase + layer.lapse * dh;
    p = layer.pBase * Math.pow(T / layer.tBase, -ISA_G0 / (ISA_R_AIR * layer.lapse));
  }

  const rho = p / (ISA_R_AIR * T);
  const a = Math.sqrt(ISA_GAMMA * ISA_R_AIR * T);
  const mu = (1.458e-6 * T * Math.sqrt(T)) / (T + 110.4);

  out.geometricAltitudeM = geometricAltitudeM;
  out.geopotentialAltitudeM = H;
  out.temperatureK = T;
  out.pressurePa = p;
  out.densityKgM3 = rho;
  out.speedOfSoundMS = a;
  out.dynamicViscosityPaS = mu;
  out.gravityMS2 = evaluateGravity(geometricAltitudeM, gravityMode);
  return out;
}
