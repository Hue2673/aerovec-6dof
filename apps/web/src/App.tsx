import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { GearControlInput } from '@aerovec/core';
import type { FighterFcsMode, FighterPilotCommand } from '@aerovec/core/fcs';
import { AvionicsAudio } from './audio/AvionicsAudio.js';
import {
  TouchJoystickOverlay,
  type TouchJoystickOutput
} from './controls/TouchJoystickOverlay.js';
import { useFullscreenLandscape } from './controls/useFullscreenLandscape.js';
import { HudCanvas } from './hud/HudCanvas.js';
import {
  OSC_GROUPS,
  OscilloscopeBuffer,
  OscilloscopeCanvas,
  type OscChannelGroup
} from './hud/OscilloscopeCanvas.js';
import {
  FlightScene,
  LIGHTING_PRESETS,
  LIGHTING_PRESET_ORDER,
  type CameraMode,
  type LightingPresetId,
  type RenderQualityTier,
  type SceneRenderInfo
} from './render/FlightScene.js';
import {
  ALL_SCENARIOS,
  SCENARIO_MAP,
  type ScenarioId,
  type ScenarioRuntimeMeta
} from './scenarios/scenarioCatalog.js';
import {
  DebriefCanvas,
  FlightRecorder,
  type FlightEvent,
  type FlightPeakStats
} from './tactical/FlightRecorder.js';
import {
  MissionDirector,
  type MissionGrade
} from './tactical/MissionDirector.js';
import {
  SimClient,
  type HotReloadReport,
  type SimAlert
} from './worker/simClient.js';
import {
  fidelityFromCode,
  TF_CUSTOM_FCS_ACTIVE,
  TF_F_AGL,
  TF_F_AIRSPEED,
  TF_F_ALPHA,
  TF_F_ALT,
  TF_F_FIDELITY,
  TF_F_GEAR_CONTACT,
  TF_F_MACH,
  TF_F_NZ,
  TF_L_WEIGHT,
  TF_PHYS_MS_PER_SIM_SEC,
  TF_PROTECTIVE_SLOWMO,
  TF_SEQ,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_MOUNTED,
  V_OFF_FLAGS,
  VEHICLE_BLOCK_STRIDE
} from './worker/simProtocol.js';

// 保持 CodeMirror 6 飞控热重载工作台独立懒加载分包
const LazyFcsWorkbench = lazy(() => import('./editor/FcsWorkbench.js'));

type DrawerTab = 'controls' | 'oscilloscope' | 'debrief' | 'workbench' | 'settings';

const FCS_MODES: readonly { readonly id: FighterFcsMode; readonly label: string }[] = [
  { id: 'normal', label: 'NORMAL' },
  { id: 'envelope_off', label: 'ENV OFF' },
  { id: 'post_stall', label: 'POST-STALL' },
  { id: 'spin_entry', label: 'SPIN ENTRY' },
  { id: 'spin_recovery', label: 'RECOVER' }
];

const CAMERA_MODES: readonly { readonly id: CameraMode; readonly label: string }[] = [
  { id: 'chase', label: '追尾' },
  { id: 'cockpit', label: '座舱' },
  { id: 'orbit', label: '轨道' },
  { id: 'missile', label: '弹体' }
];

interface MissionHudSummary {
  readonly title: string;
  readonly hint: string;
  readonly grade: MissionGrade;
  readonly progress: number;
  readonly shootCue: boolean;
}

interface DebriefSnapshot {
  readonly peaks: FlightPeakStats;
  readonly events: readonly FlightEvent[];
}

interface DebugBridge {
  getStats: () => {
    scenarioId: ScenarioId;
    cameraMode: CameraMode;
    dockOpen: boolean;
    dockTab: DrawerTab;
    timeSec: number;
    seq: number;
    airspeedMS: number;
    mach: number;
    altitudeM: number;
    aglM: number;
    alphaDeg: number;
    nzG: number;
    fidelity: string;
    tableWeight: number;
    gearContacts: number;
    mountedVehicles: number;
    releasedVehicles: number;
    physMsPerSimSec: number;
    protectiveSlowMo: boolean;
    customFcsActive: boolean;
    watchdogRecoveryCount: number;
    lastSnapshotSimSec: number;
    oscSamples: number;
    recorderSamples: number;
    drsScale: number;
    missionGrade: MissionGrade;
    shootCue: boolean;
    audioEnabled: boolean;
    longTaskCount: number;
    maxLongTaskMs: number;
    maxSceneMs: number;
    maxHudMs: number;
    maxOscMs: number;
    maxSnapshotMs: number;
    reactRenderCount: number;
    touchControlsVisible: boolean;
    qualityTier: RenderQualityTier;
    lightingPreset: LightingPresetId;
    perfBadgeVisible: boolean;
    renderInfo: SceneRenderInfo;
    isFullscreen: boolean;
    isPortrait: boolean;
    pilotCommand: FighterPilotCommand;
  };
  resetPerfCounters: () => void;
}

/**
 * 实时估算无 VSync 帧率上限时的最高帧率（每 0.5s 随当前画面负载动态变化）：
 * - 当实测帧率触及 60Hz 屏幕上限（>=55 FPS）时，优先用 WebGL2 GPU Timer Query 实测耗时，
 *   否则结合实时主线程 3D+HUD 耗时与可选硬件校准系数动态推算；
 * - 当实测帧率低于 55 FPS 时，说明尚未触及 60Hz 刷新率墙，直接返回实测帧率避免虚高。
 */
export function estimateUncappedFps(
  fps: number,
  sceneMs: number,
  hudMs: number,
  gpuMs?: number | null,
  gpuScaleFactor?: number | null
): number {
  const safeFps = Number.isFinite(fps) && fps > 0 ? fps : 0;
  if (safeFps < 55) {
    return Math.round(safeFps);
  }
  const cpuWorkMs = Math.max(
    0.5,
    (Number.isFinite(sceneMs) ? sceneMs : 0) + (Number.isFinite(hudMs) ? hudMs : 0)
  );
  let effectiveMs: number;
  if (gpuMs != null && Number.isFinite(gpuMs) && gpuMs > 0.05) {
    effectiveMs = Math.max(cpuWorkMs, gpuMs) + 0.4;
  } else if (gpuScaleFactor != null && Number.isFinite(gpuScaleFactor) && gpuScaleFactor >= 1) {
    effectiveMs = cpuWorkMs * gpuScaleFactor;
  } else {
    effectiveMs = cpuWorkMs + 0.6;
  }
  const ceiling = Math.min(999, Math.round(1000 / Math.max(0.5, effectiveMs)));
  return Math.max(Math.round(safeFps), ceiling);
}

export interface PerfBadgeExtras {
  readonly gpuMs?: number | null;
  readonly gpuScaleFactor?: number | null;
  readonly activeBenchFps?: number | null;
}

/**
 * 2Hz 纯 DOM ref 性能监测角标格式化器（紧凑排布防撞顶栏航向带，绝不触发 React 重渲染）
 */
export function formatPerfBadgeText(
  fps: number,
  drawCalls: number,
  sceneMs: number,
  hudMs: number,
  extras?: PerfBadgeExtras | number | null
): string {
  const safeFps = Number.isFinite(fps) ? Math.round(fps) : 0;
  const ex: PerfBadgeExtras =
    typeof extras === 'number' ? { activeBenchFps: extras } : extras ?? {};
  const uncappedStr =
    ex.activeBenchFps != null && Number.isFinite(ex.activeBenchFps) && ex.activeBenchFps > 0
      ? `实测 ${Math.round(ex.activeBenchFps)}`
      : `无锁 ~${estimateUncappedFps(safeFps, sceneMs, hudMs, ex.gpuMs, ex.gpuScaleFactor)}`;
  if (ex.gpuMs != null && Number.isFinite(ex.gpuMs) && ex.gpuMs > 0.05) {
    return `${safeFps} FPS · ${uncappedStr} · ${drawCalls}DC · GPU ${ex.gpuMs.toFixed(1)}ms`;
  }
  return `${safeFps} FPS · ${uncappedStr} · ${drawCalls}DC · ${sceneMs.toFixed(1)}+${hudMs.toFixed(1)}ms`;
}

/**
 * 2Hz 低频 DOM ref 更新控制器（封装节流间隔判断，便于纯单测校验零 React 重渲染）
 */
export function syncPerfBadgeDom(
  el: { textContent: string | null } | null,
  lastUpdateMs: number,
  nowMs: number,
  fps: number,
  drawCalls: number,
  sceneMs: number,
  hudMs: number,
  intervalMs = 500,
  extras?: PerfBadgeExtras | number | null
): number {
  if (!el || nowMs - lastUpdateMs < intervalMs) return lastUpdateMs;
  el.textContent = formatPerfBadgeText(fps, drawCalls, sceneMs, hudMs, extras);
  return nowMs;
}

declare global {
  interface Window {
    __AEROVEC_DEBUG__?: DebugBridge;
  }
}

function detectMobileOrTouch(): boolean {
  if (typeof window === 'undefined') return false;
  const coarse = typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
  const hasTouch = 'ontouchstart' in window || (navigator.maxTouchPoints ?? 0) > 0;
  return coarse || hasTouch || window.innerWidth <= 980 || window.innerHeight <= 520;
}

export const App: React.FC = () => {
  const renderCountRef = useRef(0);
  renderCountRef.current++;

  const {
    isFullscreen,
    isPortrait,
    fullscreenSupported,
    enterFullscreenLandscape,
    toggleFullscreen
  } = useFullscreenLandscape();

  const [scenarioId, setScenarioId] = useState<ScenarioId>('f16_combat_cruise');
  const [cameraMode, setCameraMode] = useState<CameraMode>('chase');
  // 极简默认态：无论桌面还是手机，抽屉默认关闭，把 100% 屏幕留给 3D 视景与 DCS 平显
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [drawerTab, setDrawerTab] = useState<DrawerTab>('controls');
  const [oscGroup, setOscGroup] = useState<OscChannelGroup>('attitude_loads');
  const [paused, setPaused] = useState<boolean>(false);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [audioEnabled, setAudioEnabled] = useState<boolean>(false);
  const [qualityTier, setQualityTier] = useState<RenderQualityTier>('standard');
  const [lightingPreset, setLightingPreset] = useState<LightingPresetId>('day');
  const [perfBadgeVisible, setPerfBadgeVisible] = useState<boolean>(true);
  const [touchControlsVisible, setTouchControlsVisible] = useState<boolean>(detectMobileOrTouch);
  const [touchUserOverridden, setTouchUserOverridden] = useState<boolean>(false);
  const [portraitDismissed, setPortraitDismissed] = useState<boolean>(false);
  const [enableDryden, setEnableDryden] = useState<boolean>(true);
  const [noisySensors, setNoisySensors] = useState<boolean>(false);

  const [pilotCmd, setPilotCmd] = useState<FighterPilotCommand>({
    mode: 'normal',
    pitchStick: 0,
    rollStick: 0,
    yawPedal: 0,
    throttle: 0.45
  });
  const [gearCtrl, setGearCtrl] = useState<GearControlInput>({
    deployed: false,
    noseSteerCmd: 0,
    leftBrakeCmd: 0,
    rightBrakeCmd: 0
  });
  const [meta, setMeta] = useState<ScenarioRuntimeMeta | null>(null);
  const [releasedIds, setReleasedIds] = useState<readonly string[]>([]);
  const [customFcsActive, setCustomFcsActive] = useState<boolean>(false);
  const [hotReloadReport, setHotReloadReport] = useState<HotReloadReport | null>(null);
  const [watchdogCount, setWatchdogCount] = useState<number>(0);
  const [lastSnapshotSimSec, setLastSnapshotSimSec] = useState<number>(0);
  const [alert, setAlert] = useState<SimAlert | null>(null);
  const [missionSummary, setMissionSummary] = useState<MissionHudSummary>({
    title: '近距截击',
    hint: '切入 DLZ 发射近距弹命中靶机 (CPA ≤ 25m)',
    grade: 'ACTIVE',
    progress: 0,
    shootCue: false
  });
  const [debriefData, setDebriefData] = useState<DebriefSnapshot | null>(null);

  // 高频渲染与战术黑匣子 Refs（绝不经 React state 驱动）
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const threeMountRef = useRef<HTMLDivElement | null>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const oscCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const debriefCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const perfBadgeRef = useRef<HTMLSpanElement | null>(null);
  const benchDisplayFpsRef = useRef<number | null>(null);
  const benchDisplayUntilMsRef = useRef<number>(0);
  const gpuScaleFactorRef = useRef<number | null>(null);
  const liveCpuMsRef = useRef<number>(2.0);

  const clientRef = useRef<SimClient | null>(null);
  const sceneRef = useRef<FlightScene | null>(null);
  const hudRef = useRef<HudCanvas | null>(null);
  const oscBufferRef = useRef<OscilloscopeBuffer>(new OscilloscopeBuffer());
  const oscRef = useRef<OscilloscopeCanvas | null>(null);
  const recorderRef = useRef<FlightRecorder>(new FlightRecorder());
  const debriefRef = useRef<DebriefCanvas | null>(null);
  const missionDirectorRef = useRef<MissionDirector>(new MissionDirector('f16_combat_cruise'));
  const audioRef = useRef<AvionicsAudio>(new AvionicsAudio());

  const metaRef = useRef<ScenarioRuntimeMeta | null>(null);
  const pilotRef = useRef<FighterPilotCommand>(pilotCmd);
  const gearRef = useRef<GearControlInput>(gearCtrl);
  const scenarioRef = useRef<ScenarioId>(scenarioId);
  const cameraRef = useRef<CameraMode>(cameraMode);
  const drawerOpenRef = useRef<boolean>(drawerOpen);
  const drawerTabRef = useRef<DrawerTab>(drawerTab);
  const oscGroupRef = useRef<OscChannelGroup>(oscGroup);
  const touchVisibleRef = useRef<boolean>(touchControlsVisible);
  const qualityTierRef = useRef<RenderQualityTier>(qualityTier);
  const lightingPresetRef = useRef<LightingPresetId>(lightingPreset);
  const perfBadgeVisibleRef = useRef<boolean>(perfBadgeVisible);
  const fullscreenRef = useRef<boolean>(isFullscreen);
  const portraitRef = useRef<boolean>(isPortrait);
  const lastSnapRef = useRef<number>(0);
  const lastTouchUiSyncMsRef = useRef<number>(0);
  const lastMissionKeyRef = useRef<string>('');
  const perfRef = useRef({
    longTaskCount: 0,
    maxLongTaskMs: 0,
    maxSceneMs: 0,
    maxHudMs: 0,
    maxOscMs: 0,
    maxSnapshotMs: 0
  });

  pilotRef.current = pilotCmd;
  gearRef.current = gearCtrl;
  scenarioRef.current = scenarioId;
  cameraRef.current = cameraMode;
  drawerOpenRef.current = drawerOpen;
  drawerTabRef.current = drawerTab;
  oscGroupRef.current = oscGroup;
  touchVisibleRef.current = touchControlsVisible;
  qualityTierRef.current = qualityTier;
  lightingPresetRef.current = lightingPreset;
  perfBadgeVisibleRef.current = perfBadgeVisible;
  fullscreenRef.current = isFullscreen;
  portraitRef.current = isPortrait;

  const scenarioDesc = useMemo(() => SCENARIO_MAP[scenarioId], [scenarioId]);

  const updatePilot = useCallback((patch: Partial<FighterPilotCommand>) => {
    setPilotCmd((prev) => {
      const next: FighterPilotCommand = { ...prev, ...patch };
      pilotRef.current = next;
      clientRef.current?.setPilotCommand(next);
      return next;
    });
  }, []);

  const updateGear = useCallback((patch: Partial<GearControlInput>) => {
    setGearCtrl((prev) => {
      const next: GearControlInput = { ...prev, ...patch };
      gearRef.current = next;
      clientRef.current?.setGearControl(next);
      return next;
    });
  }, []);

  /**
   * 触控双摇杆直通 Worker：严格零拖拽期 React setState 重渲染契约。
   */
  const handleTouchJoystickInput = useCallback(
    (patch: TouchJoystickOutput, commitUi = false) => {
      const curPilot = pilotRef.current;
      const nextPilot: FighterPilotCommand = {
        mode: curPilot.mode,
        throttle: patch.throttle !== undefined ? patch.throttle : curPilot.throttle,
        yawPedal: patch.yawPedal !== undefined ? patch.yawPedal : curPilot.yawPedal,
        pitchStick: patch.pitchStick !== undefined ? patch.pitchStick : curPilot.pitchStick,
        rollStick: patch.rollStick !== undefined ? patch.rollStick : curPilot.rollStick
      };
      pilotRef.current = nextPilot;
      clientRef.current?.setPilotCommand(nextPilot);

      let nextGear: GearControlInput | null = null;
      if (patch.yawPedal !== undefined) {
        nextGear = {
          ...gearRef.current,
          noseSteerCmd: patch.yawPedal
        };
        gearRef.current = nextGear;
        clientRef.current?.setGearControl(nextGear);
      }

      const controlsVisible = drawerOpenRef.current && drawerTabRef.current === 'controls';
      const now = performance.now();
      if (commitUi || (controlsVisible && now - lastTouchUiSyncMsRef.current >= 100)) {
        lastTouchUiSyncMsRef.current = now;
        setPilotCmd(nextPilot);
        if (nextGear) {
          setGearCtrl(nextGear);
        }
      }
    },
    []
  );

  // 长任务性能观测器
  useEffect(() => {
    if (typeof PerformanceObserver === 'undefined') return;
    try {
      const po = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          perfRef.current.longTaskCount++;
          if (entry.duration > perfRef.current.maxLongTaskMs) {
            perfRef.current.maxLongTaskMs = entry.duration;
          }
        }
      });
      po.observe({ entryTypes: ['longtask'] });
      return () => po.disconnect();
    } catch {
      return undefined;
    }
  }, []);

  // 初始化 Three.js + HudCanvas + SimClient + 错峰自适应 RAF 循环
  useEffect(() => {
    const threeMount = threeMountRef.current;
    const hudCanvas = hudCanvasRef.current;
    if (!threeMount || !hudCanvas) return;

    const scene = new FlightScene(threeMount);
    const hud = new HudCanvas(hudCanvas);
    const audio = audioRef.current;
    sceneRef.current = scene;
    hudRef.current = hud;

    const client = new SimClient({
      pingIntervalMs: 350,
      watchdogTimeoutMs: 1200,
      callbacks: {
        onReady: (nextMeta, restored, restoredSimSec, restoredState) => {
          metaRef.current = nextMeta;
          setMeta(nextMeta);
          scene.configureScenario(nextMeta, restored);
          if (!restored) {
            setReleasedIds([]);
            oscBufferRef.current.clear();
            recorderRef.current.clear();
            missionDirectorRef.current.reset(nextMeta.scenarioId);
            lastMissionKeyRef.current = '';
            const st = missionDirectorRef.current.state;
            setMissionSummary({
              title: st.missionTitle,
              hint: st.missionHint,
              grade: st.missionGrade,
              progress: st.missionProgress,
              shootCue: st.shootCue
            });
            const initPilot: FighterPilotCommand = {
              mode: nextMeta.defaultMode,
              pitchStick: 0,
              rollStick: 0,
              yawPedal: 0,
              throttle: nextMeta.initialThrottle
            };
            const initGear: GearControlInput = {
              deployed: nextMeta.initialGearDeployed,
              noseSteerCmd: 0,
              leftBrakeCmd: 0,
              rightBrakeCmd: 0
            };
            pilotRef.current = initPilot;
            gearRef.current = initGear;
            setPilotCmd(initPilot);
            setGearCtrl(initGear);
            setCustomFcsActive(false);
            setHotReloadReport(null);
          } else {
            lastSnapRef.current = restoredSimSec;
            setLastSnapshotSimSec(restoredSimSec);
            setCustomFcsActive(false);
            if (restoredState) {
              setReleasedIds(restoredState.releasedVehicleIds);
              if (restoredState.pilotCommand) {
                pilotRef.current = restoredState.pilotCommand;
                setPilotCmd(restoredState.pilotCommand);
              }
              if (restoredState.gearControl) {
                gearRef.current = restoredState.gearControl;
                setGearCtrl(restoredState.gearControl);
              }
            }
          }
        },
        onTelemetry: (frame) => {
          // 后台持久记录示波器环形缓冲与 5Hz 飞行黑匣子（纯 TypedArray 零 GC）
          oscBufferRef.current.pushFrame(frame);
          recorderRef.current.pushFrame(frame);
        },
        onSnapshot: (simSec) => {
          const ts0 = performance.now();
          lastSnapRef.current = simSec;
          if (drawerOpenRef.current && drawerTabRef.current === 'workbench') {
            setLastSnapshotSimSec(simSec);
          }
          const dt = performance.now() - ts0;
          if (dt > perfRef.current.maxSnapshotMs) perfRef.current.maxSnapshotMs = dt;
        },
        onHotReloadResult: (report) => {
          setHotReloadReport(report);
          setCustomFcsActive(report.active);
        },
        onVehicleReleased: (vehicleId) => {
          setReleasedIds((prev) => (prev.includes(vehicleId) ? prev : [...prev, vehicleId]));
          audio.playLaunchCue();
        },
        onAlert: (nextAlert) => {
          setAlert(nextAlert);
        },
        onWatchdogRecovered: (info) => {
          setWatchdogCount(info.recoveryCount);
          setCustomFcsActive(false);
        }
      }
    });
    clientRef.current = client;
    client.startScenario({
      scenarioId: scenarioRef.current,
      enableDryden: true,
      noisySensors: false
    });

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) {
          scene.resize(w, h);
          hud.resize(w, h);
        }
      }
    });
    if (viewportRef.current) {
      ro.observe(viewportRef.current);
    }

    let rafId = 0;
    let lastRafNow = performance.now();
    let rafIntervalEma = 16.7;
    let lastEvalSeq = -1;
    let lastUiSyncMs = 0;
    let lastPerfBadgeMs = 0;
    let lastDebriefSyncMs = 0;
    let rafFrameCounter = 0;
    let fpsWindowStartMs = lastRafNow;
    let measuredFps = 60;
    let sceneMsEma = 1.0;
    let hudMsEma = 0.8;

    const renderLoop = (now: number) => {
      const rafDt = now - lastRafNow;
      lastRafNow = now;
      if (rafDt > 0 && rafDt < 1000) {
        rafIntervalEma = rafIntervalEma * 0.85 + rafDt * 0.15;
      }
      rafFrameCounter++;
      const fpsElapsed = now - fpsWindowStartMs;
      if (fpsElapsed >= 500) {
        measuredFps = (rafFrameCounter * 1000) / fpsElapsed;
        rafFrameCounter = 0;
        fpsWindowStartMs = now;
      }

      if (!document.hidden) {
        const frame = client.getLatestFrame();
        const director = missionDirectorRef.current;

        // 仅当遥测帧推进时解算战术火控与声学状态，避免重复计算
        if (frame) {
          const seq = frame[TF_SEQ]!;
          if (seq !== lastEvalSeq) {
            lastEvalSeq = seq;
            director.update(frame, metaRef.current);
            if (audio.isEnabled()) {
              audio.update(frame, director.state);
            }
          }
        }

        // 自适应动态分辨率与 HUD 合成解耦调度（应对 4x CPU 节流与低配手机）
        scene.updateAdaptivePerformance(rafIntervalEma, now);
        hud.updateAdaptivePolicy(rafIntervalEma, now);

        const t0 = performance.now();
        const didRenderScene = scene.syncAndRender(frame, director.state.screenTarget);
        const t1 = performance.now();
        const didRenderHud = hud.render(frame, metaRef.current, director.state, now);
        const t2 = performance.now();

        if (didRenderScene) {
          sceneMsEma = sceneMsEma * 0.65 + (t1 - t0) * 0.35;
        }
        if (didRenderHud) {
          hudMsEma = hudMsEma * 0.65 + (t2 - t1) * 0.35;
        }
        liveCpuMsRef.current = Math.max(0.5, sceneMsEma + hudMsEma);

        // 2Hz 纯 DOM ref 更新真机性能角标，零 React setState 重渲染（实测提示 4s 后自动切回实时动态无锁估算）
        if (perfBadgeVisibleRef.current && perfBadgeRef.current) {
          const rInfo = scene.getRenderInfo();
          const showBench = now < benchDisplayUntilMsRef.current ? benchDisplayFpsRef.current : null;
          lastPerfBadgeMs = syncPerfBadgeDom(
            perfBadgeRef.current,
            lastPerfBadgeMs,
            now,
            measuredFps,
            rInfo.calls,
            sceneMsEma,
            hudMsEma,
            500,
            {
              gpuMs: rInfo.gpuMs,
              gpuScaleFactor: gpuScaleFactorRef.current,
              activeBenchFps: showBench
            }
          );
        }

        if (drawerOpenRef.current) {
          if (drawerTabRef.current === 'oscilloscope') {
            oscRef.current?.render(now);
          } else if (drawerTabRef.current === 'debrief') {
            debriefRef.current?.render();
            if (now - lastDebriefSyncMs > 600) {
              lastDebriefSyncMs = now;
              const rec = recorderRef.current;
              setDebriefData({
                peaks: { ...rec.peaks },
                events: rec.events.slice(-10).reverse()
              });
            }
          }
        }
        const t3 = performance.now();

        if (t1 - t0 > perfRef.current.maxSceneMs) perfRef.current.maxSceneMs = t1 - t0;
        if (t2 - t1 > perfRef.current.maxHudMs) perfRef.current.maxHudMs = t2 - t1;
        if (t3 - t2 > perfRef.current.maxOscMs) perfRef.current.maxOscMs = t3 - t2;

        // 低频（<= 2Hz）且仅在文本/状态实际变更时更新顶部极简任务胶囊，零无效 React 渲染
        if (now - lastUiSyncMs >= 500) {
          lastUiSyncMs = now;
          const ts = director.state;
          const progPct = Math.round(ts.missionProgress * 20) * 5;
          const nextKey = `${ts.missionTitle}|${ts.missionGrade}|${ts.shootCue ? 1 : 0}|${progPct}|${ts.missionHint}`;
          if (nextKey !== lastMissionKeyRef.current) {
            lastMissionKeyRef.current = nextKey;
            setMissionSummary({
              title: ts.missionTitle,
              hint: ts.missionHint,
              grade: ts.missionGrade,
              progress: ts.missionProgress,
              shootCue: ts.shootCue
            });
          }
        }
      }
      rafId = requestAnimationFrame(renderLoop);
    };
    rafId = requestAnimationFrame(renderLoop);

    window.__AEROVEC_DEBUG__ = {
      getStats: () => {
        const f = client.getLatestFrame();
        const vCount = f ? Math.round(f[TF_VEHICLE_COUNT]!) : 0;
        let mounted = 0;
        let released = 0;
        if (f) {
          for (let i = 0; i < vCount; i++) {
            const flags = Math.round(f[TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE + V_OFF_FLAGS]!);
            if ((flags & V_FLAG_MOUNTED) !== 0) mounted++;
            else released++;
          }
        }
        const ts = missionDirectorRef.current.state;
        return {
          scenarioId: scenarioRef.current,
          cameraMode: cameraRef.current,
          dockOpen: drawerOpenRef.current,
          dockTab: drawerTabRef.current,
          timeSec: f ? f[TF_TIME_SEC]! : 0,
          seq: f ? f[TF_SEQ]! : 0,
          airspeedMS: f ? f[TF_F_AIRSPEED]! : 0,
          mach: f ? f[TF_F_MACH]! : 0,
          altitudeM: f ? f[TF_F_ALT]! : 0,
          aglM: f ? f[TF_F_AGL]! : 0,
          alphaDeg: f ? (f[TF_F_ALPHA]! * 180) / Math.PI : 0,
          nzG: f ? f[TF_F_NZ]! : 0,
          fidelity: f ? fidelityFromCode(f[TF_F_FIDELITY]!) : 'placeholder',
          tableWeight: f ? f[TF_L_WEIGHT]! : 0,
          gearContacts: f ? Math.round(f[TF_F_GEAR_CONTACT]!) : 0,
          mountedVehicles: mounted,
          releasedVehicles: released,
          physMsPerSimSec: f ? f[TF_PHYS_MS_PER_SIM_SEC]! : 0,
          protectiveSlowMo: f ? f[TF_PROTECTIVE_SLOWMO]! > 0.5 : false,
          customFcsActive: f ? f[TF_CUSTOM_FCS_ACTIVE]! > 0.5 : false,
          watchdogRecoveryCount: client.getWatchdogRecoveryCount(),
          lastSnapshotSimSec: lastSnapRef.current,
          oscSamples: oscBufferRef.current.getSampleCount(),
          recorderSamples: recorderRef.current.count,
          drsScale: scene.getDrsScale(),
          missionGrade: ts.missionGrade,
          shootCue: ts.shootCue,
          audioEnabled: audio.isEnabled(),
          longTaskCount: perfRef.current.longTaskCount,
          maxLongTaskMs: perfRef.current.maxLongTaskMs,
          maxSceneMs: Number(perfRef.current.maxSceneMs.toFixed(2)),
          maxHudMs: Number(perfRef.current.maxHudMs.toFixed(2)),
          maxOscMs: Number(perfRef.current.maxOscMs.toFixed(2)),
          maxSnapshotMs: Number(perfRef.current.maxSnapshotMs.toFixed(2)),
          reactRenderCount: renderCountRef.current,
          touchControlsVisible: touchVisibleRef.current,
          qualityTier: qualityTierRef.current,
          lightingPreset: lightingPresetRef.current,
          perfBadgeVisible: perfBadgeVisibleRef.current,
          renderInfo: scene.getRenderInfo(),
          isFullscreen: fullscreenRef.current,
          isPortrait: portraitRef.current,
          pilotCommand: pilotRef.current
        };
      },
      resetPerfCounters: () => {
        perfRef.current.longTaskCount = 0;
        perfRef.current.maxLongTaskMs = 0;
        perfRef.current.maxSceneMs = 0;
        perfRef.current.maxHudMs = 0;
        perfRef.current.maxOscMs = 0;
        perfRef.current.maxSnapshotMs = 0;
        renderCountRef.current = 0;
      }
    };

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      delete window.__AEROVEC_DEBUG__;
      audio.dispose();
      client.dispose();
      scene.dispose();
      clientRef.current = null;
      sceneRef.current = null;
      hudRef.current = null;
    };
  }, []);

  // 按需挂载示波器 Canvas（仅在抽屉打开且处于“示波器”页签时挂载渲染）
  const oscMounted = drawerOpen && drawerTab === 'oscilloscope';
  useEffect(() => {
    const canvas = oscCanvasRef.current;
    if (!oscMounted || !canvas) {
      oscRef.current = null;
      return;
    }
    const osc = new OscilloscopeCanvas(canvas, oscBufferRef.current);
    osc.setChannelGroup(oscGroupRef.current);
    oscRef.current = osc;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) osc.resize(w, h);
      }
    });
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    return () => {
      ro.disconnect();
      if (oscRef.current === osc) oscRef.current = null;
    };
  }, [oscMounted]);

  // 按需挂载 TacView-Lite 复盘画布
  const debriefMounted = drawerOpen && drawerTab === 'debrief';
  useEffect(() => {
    const canvas = debriefCanvasRef.current;
    if (!debriefMounted || !canvas) {
      debriefRef.current = null;
      return;
    }
    const debrief = new DebriefCanvas(canvas, recorderRef.current);
    debriefRef.current = debrief;
    debrief.render();
    setDebriefData({
      peaks: { ...recorderRef.current.peaks },
      events: recorderRef.current.events.slice(-10).reverse()
    });

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) {
          debrief.resize(w, h);
          debrief.render();
        }
      }
    });
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    return () => {
      ro.disconnect();
      if (debriefRef.current === debrief) debriefRef.current = null;
    };
  }, [debriefMounted]);

  useEffect(() => {
    oscRef.current?.setChannelGroup(oscGroup);
  }, [oscGroup]);

  useEffect(() => {
    sceneRef.current?.setCameraMode(cameraMode);
  }, [cameraMode]);

  useEffect(() => {
    hudRef.current?.setVisible(hudVisible);
  }, [hudVisible]);

  useEffect(() => {
    sceneRef.current?.setQualityTier(qualityTier);
  }, [qualityTier]);

  useEffect(() => {
    sceneRef.current?.setLightingPreset(lightingPreset);
  }, [lightingPreset]);

  useEffect(() => {
    hudRef.current?.setTouchControlsActive(touchControlsVisible);
  }, [touchControlsVisible]);

  useEffect(() => {
    const onResize = () => {
      if (!touchUserOverridden) {
        setTouchControlsVisible(detectMobileOrTouch());
      }
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [touchUserOverridden]);

  useEffect(() => {
    if (!isPortrait) setPortraitDismissed(false);
  }, [isPortrait]);

  // 键盘飞行控制（避免干扰 CodeMirror 编辑）
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable ||
          target.closest('.cm-editor'))
      ) {
        return;
      }

      const cur = pilotRef.current;
      switch (e.key.toLowerCase()) {
        case 'w':
        case 'arrowdown':
          updatePilot({ pitchStick: Math.min(1, cur.pitchStick + 0.15) });
          break;
        case 's':
        case 'arrowup':
          updatePilot({ pitchStick: Math.max(-1, cur.pitchStick - 0.15) });
          break;
        case 'a':
        case 'arrowleft':
          updatePilot({ rollStick: Math.max(-1, cur.rollStick - 0.2) });
          break;
        case 'd':
        case 'arrowright':
          updatePilot({ rollStick: Math.min(1, cur.rollStick + 0.2) });
          break;
        case 'q':
          updatePilot({ yawPedal: Math.max(-1, cur.yawPedal - 0.2) });
          break;
        case 'e':
          updatePilot({ yawPedal: Math.min(1, cur.yawPedal + 0.2) });
          break;
        case '=':
        case '+':
          updatePilot({ throttle: Math.min(1, cur.throttle + 0.08) });
          break;
        case '-':
        case '_':
          updatePilot({ throttle: Math.max(0, cur.throttle - 0.08) });
          break;
        case ' ':
          e.preventDefault();
          clientRef.current?.releaseVehicle();
          break;
        case 'g':
          updateGear({ deployed: !gearRef.current.deployed });
          break;
        case '1':
          setCameraMode('chase');
          break;
        case '2':
          setCameraMode('cockpit');
          break;
        case '3':
          setCameraMode('orbit');
          break;
        case '4':
          setCameraMode('missile');
          break;
        case 'l':
          setLightingPreset((prev) => {
            const idx = LIGHTING_PRESET_ORDER.indexOf(prev);
            return LIGHTING_PRESET_ORDER[(idx + 1) % LIGHTING_PRESET_ORDER.length]!;
          });
          break;
        case 'm': {
          const next = audioRef.current.setEnabled(!audioRef.current.isEnabled());
          setAudioEnabled(next);
          break;
        }
        case 'escape':
          setDrawerOpen(false);
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [updatePilot, updateGear]);

  const handleScenarioChange = (nextId: ScenarioId) => {
    setScenarioId(nextId);
    setPaused(false);
    setAlert(null);
    benchDisplayUntilMsRef.current = 0;
    clientRef.current?.startScenario({
      scenarioId: nextId,
      enableDryden,
      noisySensors
    });
  };

  const handleRestart = () => {
    setPaused(false);
    setAlert(null);
    clientRef.current?.startScenario({
      scenarioId,
      enableDryden,
      noisySensors
    });
  };

  const handleTogglePause = () => {
    setPaused((prev) => {
      const next = !prev;
      clientRef.current?.setPaused(next);
      return next;
    });
  };

  const handleCycleCamera = () => {
    const idx = CAMERA_MODES.findIndex((c) => c.id === cameraMode);
    const next = CAMERA_MODES[(idx + 1) % CAMERA_MODES.length]!;
    setCameraMode(next.id);
  };

  const handleCycleLighting = () => {
    const idx = LIGHTING_PRESET_ORDER.indexOf(lightingPreset);
    const next = LIGHTING_PRESET_ORDER[(idx + 1) % LIGHTING_PRESET_ORDER.length]!;
    setLightingPreset(next);
  };

  const handleToggleAudio = () => {
    const next = audioRef.current.setEnabled(!audioEnabled);
    setAudioEnabled(next);
  };

  const handleOpenDrawerTab = (tab: DrawerTab) => {
    if (tab === 'workbench') {
      setLastSnapshotSimSec(lastSnapRef.current);
    }
    setDrawerTab(tab);
    setDrawerOpen(true);
  };

  const handleRunUncappedBench = useCallback(() => {
    const sc = sceneRef.current;
    const hud = hudRef.current;
    const client = clientRef.current;
    if (!sc) return;
    if (perfBadgeRef.current) {
      perfBadgeRef.current.textContent = '绕过60Hz实测中…';
    }
    const frame = client?.getLatestFrame() ?? null;
    const metaCur = metaRef.current;
    const tact = missionDirectorRef.current.state;
    setTimeout(() => {
      const res = sc.runUncappedBenchmark(() => {
        if (hud && frame) {
          hud.markDirty();
          hud.render(frame, metaCur, tact, performance.now());
        }
      });
      if (res.fps > 0) {
        benchDisplayFpsRef.current = res.fps;
        benchDisplayUntilMsRef.current = performance.now() + 4000;
        const cpuBase = Math.max(0.6, liveCpuMsRef.current);
        gpuScaleFactorRef.current = Math.max(1.0, Math.min(8.0, res.msPerFrame / cpuBase));
        if (perfBadgeRef.current) {
          const rInfo = sc.getRenderInfo();
          perfBadgeRef.current.textContent = formatPerfBadgeText(
            Math.min(60, res.fps),
            rInfo.calls,
            res.msPerFrame,
            0,
            { activeBenchFps: res.fps }
          );
        }
      }
    }, 16);
  }, []);

  const totalVehicles = meta?.vehicleIds.length ?? 0;
  const remainingVehicles = Math.max(0, totalVehicles - releasedIds.length);
  const brakeOn = gearCtrl.leftBrakeCmd > 0.1 || gearCtrl.rightBrakeCmd > 0.1;
  const currentCamLabel = CAMERA_MODES.find((c) => c.id === cameraMode)?.label ?? '追尾';

  return (
    <div className="app-shell">
      <section className="viewport-stage" ref={viewportRef} data-testid="viewport-stage">
        <div className="three-mount" ref={threeMountRef} />
        <canvas
          className="hud-overlay-canvas"
          ref={hudCanvasRef}
          data-testid="hud-canvas"
        />

        {/* ==================== 极简悬浮顶栏（零实体黑带，把屏幕彻底还给视景与平显） ==================== */}
        <header className="floating-top-bar">
          <div className="pill-group">
            <select
              className="pill-select"
              data-testid="scenario-select"
              aria-label="选择仿真场景"
              value={scenarioId}
              onChange={(e) => handleScenarioChange(e.target.value as ScenarioId)}
            >
              {ALL_SCENARIOS.map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.shortName}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="pill-btn"
              data-testid="btn-camera-cycle"
              title="点击循环切换视角（快捷键 1-4）"
              onClick={handleCycleCamera}
            >
              视角·{currentCamLabel}
            </button>
            <button
              type="button"
              className={`pill-btn ${lightingPreset !== 'day' ? 'is-active' : ''}`}
              data-testid="btn-lighting-cycle"
              title="点击切换三档实时光照：晴昼 / 黄金黄昏 / 暮色微光（快捷键 L）"
              onClick={handleCycleLighting}
            >
              {LIGHTING_PRESETS[lightingPreset].shortLabelZh}
            </button>
          </div>

          {/* 极简战术科目状态胶囊 */}
          <button
            type="button"
            className={`mission-pill ${missionSummary.grade !== 'ACTIVE' ? 'is-complete' : missionSummary.shootCue ? 'is-shoot' : ''}`}
            data-testid="mission-pill"
            title="点击打开 TacView-Lite 黑匣子复盘"
            onClick={() => handleOpenDrawerTab('debrief')}
          >
            <span className="mission-badge">
              {missionSummary.grade !== 'ACTIVE' ? missionSummary.grade : missionSummary.title}
            </span>
            <span className="mission-hint">{missionSummary.hint}</span>
          </button>

          <div className="pill-group">
            <button
              type="button"
              className={`pill-btn ${audioEnabled ? 'is-active' : ''}`}
              data-testid="btn-audio"
              title="机载涡扇/加力声学与语音告警（快捷键 M）"
              onClick={handleToggleAudio}
            >
              {audioEnabled ? '声学·开' : '静音'}
            </button>
            {fullscreenSupported && (
              <button
                type="button"
                className={`pill-btn ${isFullscreen ? 'is-active' : ''}`}
                data-testid="btn-fullscreen"
                onClick={() => void toggleFullscreen()}
              >
                {isFullscreen ? '退全屏' : '全屏'}
              </button>
            )}
            <button
              type="button"
              className={`pill-btn pill-btn-drawer ${drawerOpen ? 'is-active' : ''}`}
              data-testid="btn-drawer"
              onClick={() => setDrawerOpen((v) => !v)}
            >
              {drawerOpen ? '收起' : '控制台'}
            </button>
          </div>
        </header>

        {/* 2Hz 纯 DOM ref 性能监测角标（含 60Hz 实测帧率 + 无锁最高帧率估算与一键实测，零 React 重渲染） */}
        {perfBadgeVisible && (
          <div className="perf-badge-bar mono-num">
            <span
              className="perf-badge"
              data-testid="perf-badge"
              ref={perfBadgeRef}
              aria-live="off"
            >
              -- FPS · 无锁 -- · --DC · --ms
            </span>
            <button
              type="button"
              className="perf-bench-btn"
              data-testid="btn-bench-uncapped"
              title="绕过 60Hz VSync 同步实测 0.36s 真实硬件无锁帧率并校准实时估算"
              onClick={handleRunUncappedBench}
            >
              测无锁
            </button>
          </div>
        )}

        {/* ==================== 飞行员底部极简刚需操作条（4 键克制布局，与双摇杆零遮挡） ==================== */}
        <div className="pilot-action-bar" data-testid="pilot-action-bar">
          {totalVehicles > 0 && (
            <button
              type="button"
              className={`action-pill action-pill-fire ${missionSummary.shootCue ? 'is-shoot-ready' : ''}`}
              data-testid="btn-fire-vehicle"
              disabled={remainingVehicles === 0}
              onClick={() => clientRef.current?.releaseVehicle()}
            >
              发射 {remainingVehicles}/{totalVehicles}
            </button>
          )}
          <button
            type="button"
            className={`action-pill ${gearCtrl.deployed ? 'is-active' : ''}`}
            data-testid="btn-gear"
            onClick={() => updateGear({ deployed: !gearCtrl.deployed })}
          >
            起落架·{gearCtrl.deployed ? '放' : '收'}
          </button>
          <button
            type="button"
            className={`action-pill ${paused ? 'is-cyan' : ''}`}
            data-testid="btn-pause"
            onClick={handleTogglePause}
          >
            {paused ? '继续' : '暂停'}
          </button>
          <button
            type="button"
            className="action-pill"
            data-testid="btn-reset"
            onClick={handleRestart}
          >
            重置
          </button>
        </div>

        {/* 移动端 DCS 半透明刻度环双摇杆（拖拽零 React 重渲染） */}
        <TouchJoystickOverlay
          visible={touchControlsVisible}
          throttle={pilotCmd.throttle}
          pitchStick={pilotCmd.pitchStick}
          rollStick={pilotCmd.rollStick}
          yawPedal={pilotCmd.yawPedal}
          onControlInput={handleTouchJoystickInput}
        />

        {isPortrait && !portraitDismissed && (
          <div className="portrait-prompt-overlay" data-testid="portrait-prompt" role="dialog" aria-label="横屏操控提示">
            <div className="portrait-prompt-card">
              <div className="portrait-prompt-eyebrow">AEROVEC-6DOF // FLIGHT DECK</div>
              <div className="portrait-prompt-icon" aria-hidden="true">⟲</div>
              <h3>推荐横屏全屏飞行</h3>
              <p>双摇杆矢量飞控、衍射平显 HUD 与火控投影按横屏视界设计，建议一键切换横屏全屏。</p>
              <div className="portrait-prompt-actions">
                <button
                  type="button"
                  className="btn-primary"
                  data-testid="btn-enter-landscape-fs"
                  onClick={() => {
                    void enterFullscreenLandscape();
                    setPortraitDismissed(true);
                  }}
                >
                  一键全屏横屏
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  data-testid="btn-dismiss-portrait"
                  onClick={() => setPortraitDismissed(true)}
                >
                  竖屏继续
                </button>
              </div>
            </div>
          </div>
        )}

        {alert && (
          <div className={`alert-banner alert-${alert.level}`} data-testid="sim-alert" role="alert">
            <div>
              <strong>{alert.title}</strong>
              <div>{alert.message}</div>
            </div>
            <button
              type="button"
              className="alert-close"
              aria-label="关闭告警"
              onClick={() => setAlert(null)}
            >
              ×
            </button>
          </div>
        )}

        {/* ==================== 渐进式按需工程与战术抽屉（叠加滑出，开关不触发 3D 画布重建） ==================== */}
        {drawerOpen && (
          <aside className="eng-drawer" data-testid="side-dock">
            <div className="dock-tabs">
              <button
                type="button"
                data-testid="btn-tab-controls"
                className={`dock-tab ${drawerTab === 'controls' ? 'is-active' : ''}`}
                onClick={() => setDrawerTab('controls')}
              >
                飞控
              </button>
              <button
                type="button"
                data-testid="btn-tab-osc"
                className={`dock-tab ${drawerTab === 'oscilloscope' ? 'is-active' : ''}`}
                onClick={() => setDrawerTab('oscilloscope')}
              >
                示波器
              </button>
              <button
                type="button"
                data-testid="btn-tab-debrief"
                className={`dock-tab ${drawerTab === 'debrief' ? 'is-active' : ''}`}
                onClick={() => setDrawerTab('debrief')}
              >
                复盘
              </button>
              <button
                type="button"
                data-testid="btn-tab-workbench"
                className={`dock-tab ${drawerTab === 'workbench' ? 'is-active' : ''}`}
                onClick={() => {
                  setLastSnapshotSimSec(lastSnapRef.current);
                  setDrawerTab('workbench');
                }}
              >
                热重载
              </button>
              <button
                type="button"
                data-testid="btn-tab-settings"
                className={`dock-tab ${drawerTab === 'settings' ? 'is-active' : ''}`}
                onClick={() => setDrawerTab('settings')}
              >
                设置
              </button>
              <button
                type="button"
                className="dock-close-btn"
                data-testid="btn-close-dock"
                title="收起控制台"
                onClick={() => setDrawerOpen(false)}
              >
                ×
              </button>
            </div>

            <div className="dock-content">
              {drawerTab === 'controls' && (
                <>
                  <div className="scenario-note">
                    <strong>{scenarioDesc.name}</strong>
                    <div>{scenarioDesc.description}</div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">矢量飞控模式</span>
                    <div className="mode-grid">
                      {FCS_MODES.map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          data-testid={`fcs-mode-${m.id}`}
                          className={`mode-btn ${pilotCmd.mode === m.id ? 'is-active' : ''}`}
                          onClick={() => updatePilot({ mode: m.id })}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">精密杆量与油门（100Hz 电传）</span>

                    <div className="slider-row">
                      <div className="slider-label-line">
                        <span>油门 PLA（&gt;82% 加力）</span>
                        <strong>{(pilotCmd.throttle * 100).toFixed(0)}%</strong>
                      </div>
                      <input
                        type="range"
                        data-testid="slider-throttle"
                        min={0}
                        max={1}
                        step={0.01}
                        value={pilotCmd.throttle}
                        onChange={(e) => updatePilot({ throttle: Number(e.target.value) })}
                      />
                    </div>

                    <div className="slider-row">
                      <div className="slider-label-line">
                        <span>俯仰拉杆 Pitch</span>
                        <strong>{pilotCmd.pitchStick.toFixed(2)}</strong>
                      </div>
                      <input
                        type="range"
                        data-testid="slider-pitch"
                        min={-1}
                        max={1}
                        step={0.02}
                        value={pilotCmd.pitchStick}
                        onChange={(e) => updatePilot({ pitchStick: Number(e.target.value) })}
                      />
                    </div>

                    <div className="slider-row">
                      <div className="slider-label-line">
                        <span>滚转压杆 Roll</span>
                        <strong>{pilotCmd.rollStick.toFixed(2)}</strong>
                      </div>
                      <input
                        type="range"
                        data-testid="slider-roll"
                        min={-1}
                        max={1}
                        step={0.02}
                        value={pilotCmd.rollStick}
                        onChange={(e) => updatePilot({ rollStick: Number(e.target.value) })}
                      />
                    </div>

                    <div className="slider-row">
                      <div className="slider-label-line">
                        <span>偏航蹬舵 Yaw / 前轮转向</span>
                        <strong>{pilotCmd.yawPedal.toFixed(2)}</strong>
                      </div>
                      <input
                        type="range"
                        data-testid="slider-yaw"
                        min={-1}
                        max={1}
                        step={0.02}
                        value={pilotCmd.yawPedal}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          updatePilot({ yawPedal: v });
                          updateGear({ noseSteerCmd: v });
                        }}
                      />
                    </div>

                    <div className="quick-maneuver-grid">
                      <button
                        type="button"
                        className="top-btn"
                        data-testid="btn-full-ab"
                        onClick={() => updatePilot({ throttle: 1.0 })}
                      >
                        满加力推力 (100%)
                      </button>
                      <button
                        type="button"
                        className="top-btn"
                        data-testid="btn-center-stick"
                        onClick={() => {
                          updatePilot({ pitchStick: 0, rollStick: 0, yawPedal: 0 });
                          updateGear({ noseSteerCmd: 0 });
                        }}
                      >
                        操纵杆归中
                      </button>
                      <button
                        type="button"
                        className="top-btn"
                        data-testid="btn-pull-up"
                        onClick={() => updatePilot({ pitchStick: 0.45, throttle: 1.0 })}
                      >
                        拉杆爬升 / 抬头起飞
                      </button>
                      <button
                        type="button"
                        className={`top-btn ${brakeOn ? 'is-active' : ''}`}
                        data-testid="btn-brake"
                        onClick={() =>
                          updateGear({
                            leftBrakeCmd: brakeOn ? 0 : 1,
                            rightBrakeCmd: brakeOn ? 0 : 1
                          })
                        }
                      >
                        机轮刹车：{brakeOn ? '开' : '关'}
                      </button>
                    </div>
                  </div>
                </>
              )}

              {drawerTab === 'oscilloscope' && (
                <div className="osc-section is-expanded">
                  <div className="osc-header">
                    <span className="panel-section-title">MFD 实时多通道示波器</span>
                    <div className="osc-tabs">
                      {(Object.keys(OSC_GROUPS) as OscChannelGroup[]).map((gid) => (
                        <button
                          key={gid}
                          type="button"
                          data-testid={`osc-group-${gid}`}
                          className={`osc-tab ${oscGroup === gid ? 'is-active' : ''}`}
                          onClick={() => setOscGroup(gid)}
                        >
                          {gid === 'attitude_loads'
                            ? '迎角/过载'
                            : gid === 'angular_rates'
                              ? '角速率'
                              : gid === 'controls_tvc'
                                ? '舵面/TVC'
                                : '气动账本'}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="osc-canvas-wrap">
                    <canvas
                      className="osc-canvas"
                      ref={oscCanvasRef}
                      data-testid="osc-canvas"
                    />
                  </div>
                </div>
              )}

              {drawerTab === 'debrief' && (
                <div className="debrief-pane" data-testid="debrief-pane">
                  <div className="debrief-header-row">
                    <span className="panel-section-title">TacView-Lite 黑匣子复盘</span>
                    <span className="status-pill status-pill-emerald">
                      {missionSummary.grade !== 'ACTIVE' ? `评级 ${missionSummary.grade}` : missionSummary.title}
                    </span>
                  </div>

                  <div className="debrief-canvas-wrap">
                    <canvas
                      className="osc-canvas"
                      ref={debriefCanvasRef}
                      data-testid="debrief-canvas"
                    />
                  </div>

                  <div className="debrief-metrics-grid">
                    <div className="metric-cell">
                      <span>峰值马赫</span>
                      <strong className="mono-num">M {(debriefData?.peaks.maxMach ?? 0).toFixed(2)}</strong>
                    </div>
                    <div className="metric-cell">
                      <span>过载包线</span>
                      <strong className="mono-num">
                        {(debriefData?.peaks.maxNzG ?? 1).toFixed(1)}G / {(debriefData?.peaks.minNzG ?? 1).toFixed(1)}G
                      </strong>
                    </div>
                    <div className="metric-cell">
                      <span>最大迎角</span>
                      <strong className="mono-num">{(debriefData?.peaks.maxAlphaDeg ?? 0).toFixed(1)}°</strong>
                    </div>
                    <div className="metric-cell">
                      <span>最佳脱靶</span>
                      <strong className="mono-num">
                        {debriefData && debriefData.peaks.minCpaM >= 0
                          ? `${debriefData.peaks.minCpaM.toFixed(1)}m`
                          : '--'}
                      </strong>
                    </div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">战术事件时间轴</span>
                    {debriefData && debriefData.events.length > 0 ? (
                      <div className="event-log-list">
                        {debriefData.events.map((ev, idx) => (
                          <div key={`${ev.timeSec}-${idx}`} className="event-log-row">
                            <span className="mono-num">T+{ev.timeSec.toFixed(1)}s</span>
                            <strong>{ev.label}</strong>
                            <span className="mono-num">{Math.round(ev.altM)}m</span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="diag-box diag-neutral">
                        当前架次尚无重大战术事件（加力点火、突破音障、大迎角或导弹发射将自动记录）。
                      </div>
                    )}
                  </div>
                </div>
              )}

              {drawerTab === 'workbench' && (
                <Suspense fallback={<div className="diag-box diag-neutral">正在按需加载飞控热重载工作台…</div>}>
                  <LazyFcsWorkbench
                    active={customFcsActive}
                    lastReport={hotReloadReport}
                    watchdogRecoveryCount={watchdogCount}
                    lastSnapshotSimSec={lastSnapshotSimSec}
                    onHotReload={(code, label) => clientRef.current?.hotReloadFcs(code, label)}
                    onResetBaseline={() => clientRef.current?.resetFcs()}
                  />
                </Suspense>
              )}

              {drawerTab === 'settings' && (
                <>
                  <div className="control-card">
                    <span className="panel-section-title">机外与座舱视角</span>
                    <div className="mode-grid">
                      {CAMERA_MODES.map((cm) => (
                        <button
                          key={cm.id}
                          type="button"
                          data-testid={`cam-${cm.id}`}
                          className={`mode-btn ${cameraMode === cm.id ? 'is-active' : ''}`}
                          onClick={() => setCameraMode(cm.id)}
                        >
                          {cm.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">空域实时光照时段（快捷键 L）</span>
                    <div className="mode-grid">
                      {LIGHTING_PRESET_ORDER.map((pid) => (
                        <button
                          key={pid}
                          type="button"
                          data-testid={`light-${pid}`}
                          className={`mode-btn ${lightingPreset === pid ? 'is-active' : ''}`}
                          onClick={() => setLightingPreset(pid)}
                        >
                          {LIGHTING_PRESETS[pid].labelZh}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">显示与操控偏好</span>
                    <div className="quick-maneuver-grid">
                      <button
                        type="button"
                        className={`top-btn ${qualityTier === 'eco' ? 'is-cyan-active' : 'is-active'}`}
                        data-testid="btn-quality-tier"
                        onClick={() => setQualityTier((t) => (t === 'standard' ? 'eco' : 'standard'))}
                      >
                        画质：{qualityTier === 'standard' ? '标准 HD (MSAA)' : '省电 1.0x'}
                      </button>
                      <button
                        type="button"
                        className={`top-btn ${hudVisible ? 'is-active' : ''}`}
                        data-testid="btn-toggle-hud"
                        onClick={() => setHudVisible((v) => !v)}
                      >
                        衍射平显：{hudVisible ? '开' : '关'}
                      </button>
                      <button
                        type="button"
                        className={`top-btn ${touchControlsVisible ? 'is-active' : ''}`}
                        data-testid="btn-toggle-joystick"
                        onClick={() => {
                          setTouchUserOverridden(true);
                          setTouchControlsVisible((v) => !v);
                        }}
                      >
                        双摇杆：{touchControlsVisible ? '开' : '关'}
                      </button>
                      <button
                        type="button"
                        className={`top-btn ${audioEnabled ? 'is-active' : ''}`}
                        onClick={handleToggleAudio}
                      >
                        机载声学：{audioEnabled ? '开' : '静音'}
                      </button>
                      <button
                        type="button"
                        className={`top-btn ${perfBadgeVisible ? 'is-cyan-active' : ''}`}
                        data-testid="btn-toggle-perf-badge"
                        onClick={() => setPerfBadgeVisible((v) => !v)}
                      >
                        性能角标：{perfBadgeVisible ? '开' : '关'}
                      </button>
                    </div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">高保真环境与传感器</span>
                    <label className="toggle-row">
                      <span>MIL-F-8785C 连续 Dryden 湍流（重启生效）</span>
                      <input
                        type="checkbox"
                        checked={enableDryden}
                        onChange={(e) => {
                          const v = e.target.checked;
                          setEnableDryden(v);
                          clientRef.current?.startScenario({
                            scenarioId,
                            enableDryden: v,
                            noisySensors
                          });
                        }}
                      />
                    </label>
                    <label className="toggle-row">
                      <span>偏心 IMU 带噪与延迟 SensorBus</span>
                      <input
                        type="checkbox"
                        checked={noisySensors}
                        onChange={(e) => {
                          const v = e.target.checked;
                          setNoisySensors(v);
                          clientRef.current?.startScenario({
                            scenarioId,
                            enableDryden,
                            noisySensors: v
                          });
                        }}
                      />
                    </label>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">桌面键盘快捷键</span>
                    <div className="hotkey-list mono-num">
                      <span>W / S · 俯仰拉推杆</span>
                      <span>A / D · 左右滚转</span>
                      <span>Q / E · 偏航 / 前轮</span>
                      <span>+ / - · 油门增减</span>
                      <span>Space · 发射验证弹</span>
                      <span>G · 收放起落架</span>
                      <span>1 - 4 · 切换 4 路视角</span>
                      <span>L · 切换晴昼/黄昏/暮色</span>
                      <span>M · 开关机载声学</span>
                    </div>
                  </div>
                </>
              )}
            </div>
          </aside>
        )}
      </section>
    </div>
  );
};
