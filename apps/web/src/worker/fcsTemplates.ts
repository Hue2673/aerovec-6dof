export interface SandboxFcsState {
  readonly dtSec: number;
  readonly airspeedMS: number;
  readonly mach: number;
  readonly alphaRad: number;
  readonly betaRad: number;
  readonly dynamicPressurePa: number;
  readonly nzG: number;
  readonly pRadS: number;
  readonly qRadS: number;
  readonly rRadS: number;
  /** 具备俯仰矢量能力的喷口轴索引（F-16: [0], HARV: [0, 2], Su-35: [0, 1]） */
  readonly pitchNozzleIndices: readonly number[];
  readonly pilot: {
    readonly mode: string;
    readonly pitchStick: number;
    readonly rollStick: number;
    readonly yawPedal: number;
    readonly throttle: number;
  };
}

export interface SandboxFcsOutput {
  deltaECmdRad: number;
  deltaACmdRad: number;
  deltaRCmdRad: number;
  throttleCmd: number;
  /** 矢量喷口各轴偏转指令 (rad)，长度随当前机型自动匹配 */
  nozzleCmdsRad: number[];
}

export interface FcsTemplatePreset {
  readonly id: string;
  readonly name: string;
  readonly badge: string;
  readonly description: string;
  readonly code: string;
}

export const FCS_TEMPLATES: readonly FcsTemplatePreset[] = [
  {
    id: 'baseline',
    name: '标杆矢量飞控（透传）',
    badge: 'BASELINE',
    description: '直接透传内置 100Hz 标杆矢量飞控输出，可作为改参起点。',
    code: `// AeroVec-6DOF 100Hz 飞控热重载沙盒（TypeScript / JavaScript）
// 可用参数：
//   state    : 只读传感器状态 { airspeedMS, mach, alphaRad, betaRad, nzG, pRadS, qRadS, rRadS, pitchNozzleIndices, pilot }
//   baseline : 内置标杆矢量飞控当拍计算结果（只读参考）
//   out      : 可写舵面/油门/矢量喷口输出（自动做限幅与 NaN 保护）
//   clamp(v, lo, hi) : 安全限幅工具函数

function stepFcs(state: SandboxFcsState, baseline: SandboxFcsOutput, out: SandboxFcsOutput): void {
  // 默认透传标杆控制律
  out.deltaECmdRad = baseline.deltaECmdRad;
  out.deltaACmdRad = baseline.deltaACmdRad;
  out.deltaRCmdRad = baseline.deltaRCmdRad;
  out.throttleCmd = baseline.throttleCmd;
}
`
  },
  {
    id: 'high_damping',
    name: '高阻尼增稳改参示例',
    badge: 'TUNED',
    description: '在标杆控制律基础上增强俯仰/滚转角速率阻尼，可在示波器实时对比超调收敛。',
    code: `// 俯仰与滚转增稳阻尼改参示例（不重置飞行能量热切换）
// 符号约定：deltaE > 0 低头（负 Cm），deltaA > 0 右滚（正 Cl），deltaR > 0 左偏（负 Cn）

const KQ_EXTRA = 0.28; // 额外俯仰速率阻尼增益 (rad / (rad/s))
const KP_EXTRA = 0.16; // 额外滚转速率阻尼增益 (rad / (rad/s))
const KR_EXTRA = 0.20; // 额外偏航速率阻尼增益 (rad / (rad/s))

function stepFcs(state: SandboxFcsState, baseline: SandboxFcsOutput, out: SandboxFcsOutput): void {
  const qScale = clamp(18000 / Math.max(state.dynamicPressurePa, 2500), 0.35, 1.8);

  // q > 0（抬头角速率）时增大正 deltaE 抑制抬头
  out.deltaECmdRad = baseline.deltaECmdRad + KQ_EXTRA * qScale * state.qRadS;
  // p > 0（右滚角速率）时减小 deltaA 抑制右滚
  out.deltaACmdRad = baseline.deltaACmdRad - KP_EXTRA * qScale * state.pRadS;
  // r > 0（右偏角速率）时增大正 deltaR（左偏力矩）抑制右偏
  out.deltaRCmdRad = baseline.deltaRCmdRad + KR_EXTRA * qScale * state.rRadS;
  out.throttleCmd = baseline.throttleCmd;
}
`
  },
  {
    id: 'tvc_boost',
    name: '大迎角矢量推力增强',
    badge: 'TVC+',
    description: '在迎角超过 14° 时仅对具备俯仰矢量的喷口轴叠加俯仰辅助偏转，避免误驱动偏航轴。',
    code: `// 大迎角矢量推力辅助示例（兼容 F-16 AVEN / HARV / Su-35 双喷口）
// 符号约定：喷口俯仰角 < 0 产生抬头力矩（+My），故拉杆抬头 (+pitchStick) 叠加负向俯仰偏转
const ALPHA_GATE_RAD = 14 * (Math.PI / 180);

function stepFcs(state: SandboxFcsState, baseline: SandboxFcsOutput, out: SandboxFcsOutput): void {
  out.deltaECmdRad = baseline.deltaECmdRad;
  out.deltaACmdRad = baseline.deltaACmdRad;
  out.deltaRCmdRad = baseline.deltaRCmdRad;
  out.throttleCmd = baseline.throttleCmd;

  if (state.alphaRad > ALPHA_GATE_RAD && state.pitchNozzleIndices.length > 0) {
    const pitchBoost = clamp(-(state.pilot.pitchStick * 0.22) + 0.18 * state.qRadS, -0.24, 0.24);
    for (let i = 0; i < state.pitchNozzleIndices.length; i++) {
      const idx = state.pitchNozzleIndices[i]!;
      out.nozzleCmdsRad[idx] = clamp((baseline.nozzleCmdsRad[idx] ?? 0) + pitchBoost * 0.45, -0.32, 0.32);
    }
  }
}
`
  },
  {
    id: 'watchdog_hang',
    name: '死循环看门狗压测 while(true){}',
    badge: 'WATCHDOG',
    description: '主动触发 Worker 卡死，验证主线程看门狗立即 terminate 并从最近 1Hz 快照恢复现场。',
    code: `// 警告：此模板用于验收看门狗保护机制！
// 点击“热重载并运行”后，Worker 将在下一 100Hz 飞控拍内卡死，
// 主线程心跳看门狗将在约 1.2s 内秒杀卡死线程、重建世界并从 1Hz 快照无缝恢复，同时回退标杆飞控。

function stepFcs(_state: SandboxFcsState, _baseline: SandboxFcsOutput, _out: SandboxFcsOutput): void {
  while (true) {
    // 模拟恶意或错误控制律死循环
  }
}
`
  }
];
