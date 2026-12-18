import { transform } from 'sucrase';
import type { FighterFcsOutput, FighterFcsStepInput } from '@aerovec/core/fcs';
import type { FighterCustomFcsHook } from '@aerovec/core/world';
import {
  FCS_TEMPLATES,
  type FcsTemplatePreset,
  type SandboxFcsOutput,
  type SandboxFcsState
} from './fcsTemplates.js';

export {
  FCS_TEMPLATES,
  type FcsTemplatePreset,
  type SandboxFcsOutput,
  type SandboxFcsState
};

export interface FcsCompileResult {
  readonly ok: boolean;
  readonly hook?: FighterCustomFcsHook;
  readonly error?: string;
  readonly line?: number;
  readonly column?: number;
  readonly compileMs: number;
}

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

const SHADOWED_GLOBALS = [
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
  'Reflect',
  'Proxy',
  'Atomics',
  'SharedArrayBuffer',
  'setTimeout',
  'setInterval',
  'navigator',
  'location',
  'caches',
  'indexedDB',
  'crypto'
] as const;

/**
 * 阻止通过原型链 constructor / __proto__ / 动态 import() / eval 进行显式沙盒逃逸。
 * 仅检查词法标识符或属性访问，避免误伤常规数学与控制律代码。
 */
function checkSandboxEscapePatterns(transpiledJs: string): string | null {
  if (/\beval\b/.test(transpiledJs)) {
    return '沙盒安全限制：禁止在飞控脚本中调用 eval';
  }
  if (/\bimport\s*\(/.test(transpiledJs)) {
    return '沙盒安全限制：禁止在飞控脚本中调用动态 import()';
  }
  if (/\b__proto__\b/.test(transpiledJs)) {
    return '沙盒安全限制：禁止访问 __proto__';
  }
  if (/\bconstructor\b/.test(transpiledJs)) {
    return '沙盒安全限制：禁止通过 constructor 访问原型链或 Function 构造器';
  }
  return null;
}

/**
 * 使用 sucrase 即时转译用户 TS/JS 飞控脚本，并构造受限参数工厂沙盒钩子：
 * - 遮蔽 Worker / 网络 / 动态求值 / 反射等敏感全局标识并拦截原型链逃逸；
 * - 输入状态与俯仰喷口索引做合理范围裁剪；
 * - 用户执行与输出回写全链路处于异常保护下，任何破坏 out 结构（如置 null）均安全回退标杆飞控；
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

  const escapeErr = checkSandboxEscapePatterns(transpiled);
  if (escapeErr) {
    return {
      ok: false,
      error: escapeErr,
      compileMs: performance.now() - t0
    };
  }

  let userStepFn: CompiledUserStepFn;
  try {
    const factory = new Function(
      'Math',
      'clamp',
      ...SHADOWED_GLOBALS,
      `"use strict";\n${transpiled}\nif (typeof stepFcs !== 'function') { throw new Error('必须定义函数 stepFcs(state, baseline, out)'); }\nreturn stepFcs;`
    ) as (...args: unknown[]) => CompiledUserStepFn;

    const undefinedSlots = new Array<undefined>(SHADOWED_GLOBALS.length).fill(undefined);
    userStepFn = factory(Math, clamp, ...undefinedSlots);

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
  const pitchNozzleIndices: number[] = [];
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
    pitchNozzleIndices,
    pilot: pilotView
  };
  const baselineNozzles: number[] = [];
  const outNozzles: number[] = [];
  const baselineView: SandboxFcsOutput = {
    deltaECmdRad: 0,
    deltaACmdRad: 0,
    deltaRCmdRad: 0,
    throttleCmd: 0,
    nozzleCmdsRad: baselineNozzles
  };
  const outView: SandboxFcsOutput = {
    deltaECmdRad: 0,
    deltaACmdRad: 0,
    deltaRCmdRad: 0,
    throttleCmd: 0,
    nozzleCmdsRad: outNozzles
  };

  let faulted = false;
  let lastUnitShapeKey = '';

  const hook: FighterCustomFcsHook = (
    input: FighterFcsStepInput,
    baseline: FighterFcsOutput,
    out: FighterFcsOutput
  ): void => {
    if (faulted) return;

    // 1. 输入状态裁剪与结构恢复（防止用户脚本上一拍覆盖引用属性）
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
    stateView.pilot = pilotView;
    stateView.pitchNozzleIndices = pitchNozzleIndices;
    pilotView.mode = input.pilot.mode;
    pilotView.pitchStick = clamp(input.pilot.pitchStick, -1, 1);
    pilotView.rollStick = clamp(input.pilot.rollStick, -1, 1);
    pilotView.yawPedal = clamp(input.pilot.yawPedal, -1, 1);
    pilotView.throttle = clamp(input.pilot.throttle, 0, 1);

    // 2. 展平喷口指令并重建俯仰喷口轴索引（每个发动机第 0 轴为俯仰/单平面外倾轴）
    let totalAxes = 0;
    let shapeKey = '';
    for (let u = 0; u < baseline.nozzleAngleCmdsRad.length; u++) {
      const len = baseline.nozzleAngleCmdsRad[u]!.length;
      totalAxes += len;
      shapeKey += `${len},`;
    }
    if (shapeKey !== lastUnitShapeKey) {
      lastUnitShapeKey = shapeKey;
      pitchNozzleIndices.length = 0;
      let offset = 0;
      for (let u = 0; u < baseline.nozzleAngleCmdsRad.length; u++) {
        const len = baseline.nozzleAngleCmdsRad[u]!.length;
        if (len > 0) {
          pitchNozzleIndices.push(offset);
        }
        offset += len;
      }
    }

    baselineNozzles.length = totalAxes;
    outNozzles.length = totalAxes;
    baselineView.nozzleCmdsRad = baselineNozzles;
    outView.nozzleCmdsRad = outNozzles;

    let idx = 0;
    for (let u = 0; u < baseline.nozzleAngleCmdsRad.length; u++) {
      const arr = baseline.nozzleAngleCmdsRad[u]!;
      for (let j = 0; j < arr.length; j++) {
        const val = arr[j]!;
        baselineNozzles[idx] = val;
        outNozzles[idx] = val;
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

      // 3. 安全写回内核输出（受 try/catch 保护，防止用户破坏 out 结构导致 Worker 崩溃）
      if (typeof outView.deltaECmdRad === 'number' && Number.isFinite(outView.deltaECmdRad)) {
        out.deltaECmdRad = clamp(outView.deltaECmdRad, -0.6, 0.6);
      }
      if (typeof outView.deltaACmdRad === 'number' && Number.isFinite(outView.deltaACmdRad)) {
        out.deltaACmdRad = clamp(outView.deltaACmdRad, -0.6, 0.6);
      }
      if (typeof outView.deltaRCmdRad === 'number' && Number.isFinite(outView.deltaRCmdRad)) {
        out.deltaRCmdRad = clamp(outView.deltaRCmdRad, -0.6, 0.6);
      }
      if (typeof outView.throttleCmd === 'number' && Number.isFinite(outView.throttleCmd)) {
        out.throttleCmd = clamp(outView.throttleCmd, 0, 1);
      }

      const candidateNozzles = outView.nozzleCmdsRad;
      if (Array.isArray(candidateNozzles)) {
        let k = 0;
        for (let u = 0; u < out.nozzleAngleCmdsRad.length; u++) {
          const dst = out.nozzleAngleCmdsRad[u]!;
          for (let j = 0; j < dst.length; j++) {
            const v = candidateNozzles[k];
            if (typeof v === 'number' && Number.isFinite(v)) {
              dst[j] = clamp(v, -0.5, 0.5);
            }
            k++;
          }
        }
      }
    } catch (err) {
      faulted = true;
      onRuntimeError?.(err);
      return;
    }
  };

  return {
    ok: true,
    hook,
    compileMs: performance.now() - t0
  };
}
