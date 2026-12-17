import { transform } from 'sucrase';
import type { FighterFcsOutput, FighterFcsStepInput } from '@aerovec/core/fcs';
import type { FighterCustomFcsHook } from '@aerovec/core/world';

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

export interface FcsCompileResult {
  readonly ok: boolean;
  readonly hook?: FighterCustomFcsHook;
  readonly error?: string;
  readonly line?: number;
  readonly column?: number;
  readonly compileMs: number;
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
//   state    : 只读传感器状态 { airspeedMS, mach, alphaRad, betaRad, nzG, pRadS, qRadS, rRadS, pilot }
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
    description: '在迎角超过 14° 时放大 TVC 矢量喷口俯仰辅助偏转，加速机头指向恢复。',
    code: `// 大迎角矢量推力辅助示例（兼容 F-16 AVEN / HARV / Su-35 双喷口）
const ALPHA_GATE_RAD = 14 * (Math.PI / 180);

function stepFcs(state: SandboxFcsState, baseline: SandboxFcsOutput, out: SandboxFcsOutput): void {
  out.deltaECmdRad = baseline.deltaECmdRad;
  out.deltaACmdRad = baseline.deltaACmdRad;
  out.deltaRCmdRad = baseline.deltaRCmdRad;
  out.throttleCmd = baseline.throttleCmd;

  if (state.alphaRad > ALPHA_GATE_RAD && out.nozzleCmdsRad.length > 0) {
    const pitchBoost = clamp((state.pilot.pitchStick * 0.22) - 0.18 * state.qRadS, -0.24, 0.24);
    for (let i = 0; i < out.nozzleCmdsRad.length; i++) {
      out.nozzleCmdsRad[i] = clamp(baseline.nozzleCmdsRad[i]! + pitchBoost * 0.45, -0.32, 0.32);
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

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function extractLineColFromError(err: unknown): { line?: number; column?: number } {
  if (err && typeof err === 'object') {
    const loc = (err as { loc?: { line?: number; column?: number } }).loc;
    if (loc && typeof loc.line === 'number') {
      return { line: loc.line, column: loc.column };
    }
    const stack = (err as { stack?: string }).stack;
    if (typeof stack === 'string') {
      const m = stack.match(/<anonymous>:(\d+):(\d+)/);
      if (m) {
        // new Function header wrapper adds 2 lines
        return { line: Math.max(1, Number(m[1]) - 2), column: Number(m[2]) };
      }
    }
  }
  return {};
}

type CompiledUserStepFn = (
  state: SandboxFcsState,
  baseline: SandboxFcsOutput,
  out: SandboxFcsOutput
) => void;

/**
 * 使用 sucrase 即时转译用户 TS/JS 飞控脚本，并构造受限参数工厂沙盒钩子：
 * - 遮蔽 Worker / 网络 / 动态求值全局对象；
 * - 输入状态做合理范围裁剪；
 * - 运行时抛异常可被外层捕获并回退标杆飞控；
 * - 输出限幅与 NaN 防护在沙盒和内核双层执行。
 */
export function compileSandboxedFcs(
  sourceCode: string,
  onRuntimeError?: (err: unknown) => void
): FcsCompileResult {
  const t0 = performance.now();

  let transpiled = '';
  try {
    const res = transform(sourceCode, {
      transforms: ['typescript'],
      production: true
    });
    transpiled = res.code;
  } catch (err) {
    const pos = extractLineColFromError(err);
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      line: pos.line,
      column: pos.column,
      compileMs: performance.now() - t0
    };
  }

  let userStepFn: CompiledUserStepFn;
  try {
    // 通过受限形参列表遮蔽敏感全局标识，仅暴露 Math 与 clamp
    const factory = new Function(
      'Math',
      'clamp',
      'window',
      'self',
      'globalThis',
      'postMessage',
      'fetch',
      'XMLHttpRequest',
      'importScripts',
      'Worker',
      'WebSocket',
      'Function',
      `"use strict";\n${transpiled}\nif (typeof stepFcs !== 'function') { throw new Error('必须定义函数 stepFcs(state, baseline, out)'); }\nreturn stepFcs;`
    ) as (...args: unknown[]) => CompiledUserStepFn;

    userStepFn = factory(
      Math,
      clamp,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined
    );

    if (typeof userStepFn !== 'function') {
      return {
        ok: false,
        error: '脚本未导出有效的 stepFcs(state, baseline, out) 函数',
        compileMs: performance.now() - t0
      };
    }
  } catch (err) {
    const pos = extractLineColFromError(err);
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      line: pos.line,
      column: pos.column,
      compileMs: performance.now() - t0
    };
  }

  // 预分配热路径沙盒状态对象（零堆分配）
  const pilotView = {
    mode: 'normal',
    pitchStick: 0,
    rollStick: 0,
    yawPedal: 0,
    throttle: 0
  };
  const stateView = {
    dtSec: 0.01,
    airspeedMS: 0,
    mach: 0,
    alphaRad: 0,
    betaRad: 0,
    dynamicPressurePa: 0,
    nzG: 1,
    pRadS: 0,
    qRadS: 0,
    rRadS: 0,
    pilot: pilotView
  };
  const baselineView: SandboxFcsOutput = {
    deltaECmdRad: 0,
    deltaACmdRad: 0,
    deltaRCmdRad: 0,
    throttleCmd: 0,
    nozzleCmdsRad: []
  };
  const outView: SandboxFcsOutput = {
    deltaECmdRad: 0,
    deltaACmdRad: 0,
    deltaRCmdRad: 0,
    throttleCmd: 0,
    nozzleCmdsRad: []
  };

  let faulted = false;

  const hook: FighterCustomFcsHook = (
    input: FighterFcsStepInput,
    baseline: FighterFcsOutput,
    out: FighterFcsOutput
  ): void => {
    if (faulted) return;

    // 1. 输入状态裁剪
    stateView.dtSec = clamp(input.dtSec, 0.001, 0.1);
    stateView.airspeedMS = clamp(input.airspeedMS, 0, 2000);
    stateView.mach = clamp(input.mach, 0, 6);
    stateView.alphaRad = clamp(input.alphaRad, -Math.PI, Math.PI);
    stateView.betaRad = clamp(input.betaRad, -Math.PI / 2, Math.PI / 2);
    stateView.dynamicPressurePa = clamp(input.dynamicPressurePa, 0, 5e5);
    stateView.nzG = clamp(input.nzG, -20, 30);
    stateView.pRadS = clamp(input.omegaBodyRadS[0] ?? 0, -20, 20);
    stateView.qRadS = clamp(input.omegaBodyRadS[1] ?? 0, -20, 20);
    stateView.rRadS = clamp(input.omegaBodyRadS[2] ?? 0, -20, 20);
    pilotView.mode = input.pilot.mode;
    pilotView.pitchStick = clamp(input.pilot.pitchStick, -1, 1);
    pilotView.rollStick = clamp(input.pilot.rollStick, -1, 1);
    pilotView.yawPedal = clamp(input.pilot.yawPedal, -1, 1);
    pilotView.throttle = clamp(input.pilot.throttle, 0, 1);

    // 2. 展平喷口指令
    let totalAxes = 0;
    for (let u = 0; u < baseline.nozzleAngleCmdsRad.length; u++) {
      totalAxes += baseline.nozzleAngleCmdsRad[u]!.length;
    }
    if (baselineView.nozzleCmdsRad.length !== totalAxes) {
      baselineView.nozzleCmdsRad.length = totalAxes;
      outView.nozzleCmdsRad.length = totalAxes;
    }
    let idx = 0;
    for (let u = 0; u < baseline.nozzleAngleCmdsRad.length; u++) {
      const arr = baseline.nozzleAngleCmdsRad[u]!;
      for (let j = 0; j < arr.length; j++) {
        const val = arr[j]!;
        baselineView.nozzleCmdsRad[idx] = val;
        outView.nozzleCmdsRad[idx] = val;
        idx++;
      }
    }

    baselineView.deltaECmdRad = baseline.deltaECmdRad;
    baselineView.deltaACmdRad = baseline.deltaACmdRad;
    baselineView.deltaRCmdRad = baseline.deltaRCmdRad;
    baselineView.throttleCmd = baseline.throttleCmd;

    outView.deltaECmdRad = baseline.deltaECmdRad;
    outView.deltaACmdRad = baseline.deltaACmdRad;
    outView.deltaRCmdRad = baseline.deltaRCmdRad;
    outView.throttleCmd = baseline.throttleCmd;

    try {
      userStepFn(stateView, baselineView, outView);
    } catch (err) {
      faulted = true;
      onRuntimeError?.(err);
      return;
    }

    // 3. 写回内核输出（内核还将按实际作动器物理限位再次限幅）
    if (Number.isFinite(outView.deltaECmdRad)) {
      out.deltaECmdRad = clamp(outView.deltaECmdRad, -0.6, 0.6);
    }
    if (Number.isFinite(outView.deltaACmdRad)) {
      out.deltaACmdRad = clamp(outView.deltaACmdRad, -0.6, 0.6);
    }
    if (Number.isFinite(outView.deltaRCmdRad)) {
      out.deltaRCmdRad = clamp(outView.deltaRCmdRad, -0.6, 0.6);
    }
    if (Number.isFinite(outView.throttleCmd)) {
      out.throttleCmd = clamp(outView.throttleCmd, 0, 1);
    }

    let k = 0;
    for (let u = 0; u < out.nozzleAngleCmdsRad.length; u++) {
      const dst = out.nozzleAngleCmdsRad[u]!;
      for (let j = 0; j < dst.length; j++) {
        const v = outView.nozzleCmdsRad[k];
        if (typeof v === 'number' && Number.isFinite(v)) {
          dst[j] = clamp(v, -0.5, 0.5);
        }
        k++;
      }
    }
  };

  return {
    ok: true,
    hook,
    compileMs: performance.now() - t0
  };
}
