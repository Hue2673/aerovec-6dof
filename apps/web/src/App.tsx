import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { GearControlInput } from '@aerovec/core';
import type { FighterFcsMode, FighterPilotCommand } from '@aerovec/core/fcs';
import {
  TouchJoystickOverlay,
  type TouchJoystickOutput
} from './controls/TouchJoystickOverlay.js';
import { useFullscreenLandscape } from './controls/useFullscreenLandscape.js';
import { FcsWorkbench } from './editor/FcsWorkbench.js';
import { HudCanvas } from './hud/HudCanvas.js';
import {
  OSC_GROUPS,
  OscilloscopeCanvas,
  type OscChannelGroup
} from './hud/OscilloscopeCanvas.js';
import { FlightScene, type CameraMode } from './render/FlightScene.js';
import {
  ALL_SCENARIOS,
  SCENARIO_MAP,
  type ScenarioId,
  type ScenarioRuntimeMeta
} from './scenarios/assetCatalog.js';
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

type DockTab = 'controls' | 'oscilloscope' | 'workbench';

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

interface DebugBridge {
  getStats: () => {
    scenarioId: ScenarioId;
    cameraMode: CameraMode;
    dockOpen: boolean;
    dockTab: DockTab;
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
    longTaskCount: number;
    maxLongTaskMs: number;
    maxSceneMs: number;
    maxHudMs: number;
    maxOscMs: number;
    maxSnapshotMs: number;
    touchControlsVisible: boolean;
    isFullscreen: boolean;
    isPortrait: boolean;
    pilotCommand: FighterPilotCommand;
  };
  resetPerfCounters: () => void;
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
  const isCompactInitial = typeof window !== 'undefined' && (window.innerWidth < 1024 || window.innerHeight < 520);
  const {
    isFullscreen,
    isPortrait,
    fullscreenSupported,
    enterFullscreenLandscape,
    toggleFullscreen
  } = useFullscreenLandscape();

  const [scenarioId, setScenarioId] = useState<ScenarioId>('f16_combat_cruise');
  const [cameraMode, setCameraMode] = useState<CameraMode>('chase');
  const [dockOpen, setDockOpen] = useState<boolean>(!isCompactInitial);
  const [dockTab, setDockTab] = useState<DockTab>('controls');
  const [oscGroup, setOscGroup] = useState<OscChannelGroup>('attitude_loads');
  const [paused, setPaused] = useState<boolean>(false);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [touchControlsVisible, setTouchControlsVisible] = useState<boolean>(detectMobileOrTouch);
  const [touchUserOverridden, setTouchUserOverridden] = useState<boolean>(false);
  const [portraitDismissed, setPortraitDismissed] = useState<boolean>(false);
  const [enableDryden, setEnableDryden] = useState<boolean>(true);
  const [noisySensors, setNoisySensors] = useState<boolean>(false);

  // 低频 UI 控制状态（高频遥测严禁入 React state）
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

  // 高频渲染对象 Refs
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const threeMountRef = useRef<HTMLDivElement | null>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const oscCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const clientRef = useRef<SimClient | null>(null);
  const sceneRef = useRef<FlightScene | null>(null);
  const hudRef = useRef<HudCanvas | null>(null);
  const oscRef = useRef<OscilloscopeCanvas | null>(null);
  const metaRef = useRef<ScenarioRuntimeMeta | null>(null);
  const pilotRef = useRef<FighterPilotCommand>(pilotCmd);
  const gearRef = useRef<GearControlInput>(gearCtrl);
  const scenarioRef = useRef<ScenarioId>(scenarioId);
  const cameraRef = useRef<CameraMode>(cameraMode);
  const dockOpenRef = useRef<boolean>(dockOpen);
  const dockTabRef = useRef<DockTab>(dockTab);
  const touchVisibleRef = useRef<boolean>(touchControlsVisible);
  const fullscreenRef = useRef<boolean>(isFullscreen);
  const portraitRef = useRef<boolean>(isPortrait);
  const lastSnapRef = useRef<number>(0);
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
  dockOpenRef.current = dockOpen;
  dockTabRef.current = dockTab;
  touchVisibleRef.current = touchControlsVisible;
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

  const handleTouchJoystickInput = useCallback(
    (patch: TouchJoystickOutput) => {
      const nextPilot: FighterPilotCommand = {
        ...pilotRef.current,
        ...(patch.throttle !== undefined ? { throttle: patch.throttle } : {}),
        ...(patch.yawPedal !== undefined ? { yawPedal: patch.yawPedal } : {}),
        ...(patch.pitchStick !== undefined ? { pitchStick: patch.pitchStick } : {}),
        ...(patch.rollStick !== undefined ? { rollStick: patch.rollStick } : {})
      };
      pilotRef.current = nextPilot;
      clientRef.current?.setPilotCommand(nextPilot);
      setPilotCmd(nextPilot);

      if (patch.yawPedal !== undefined) {
        const nextGear: GearControlInput = {
          ...gearRef.current,
          noseSteerCmd: patch.yawPedal
        };
        gearRef.current = nextGear;
        clientRef.current?.setGearControl(nextGear);
        setGearCtrl(nextGear);
      }
    },
    []
  );

  // 长任务性能观测器（用于 4x CPU 节流验收门禁）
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

  // 初始化 Three.js + HudCanvas + SimClient 与 60Hz RAF 同步循环
  useEffect(() => {
    const threeMount = threeMountRef.current;
    const hudCanvas = hudCanvasRef.current;
    if (!threeMount || !hudCanvas) return;

    const scene = new FlightScene(threeMount);
    const hud = new HudCanvas(hudCanvas);
    sceneRef.current = scene;
    hudRef.current = hud;

    const client = new SimClient({
      pingIntervalMs: 350,
      watchdogTimeoutMs: 1200,
      callbacks: {
        onReady: (nextMeta, restored, restoredSimSec) => {
          metaRef.current = nextMeta;
          setMeta(nextMeta);
          scene.configureScenario(nextMeta);
          if (!restored) {
            setReleasedIds([]);
            oscRef.current?.clear();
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
          }
        },
        onTelemetry: (frame) => {
          // 收到 Worker 遥测帧后直接喂给原生 Canvas 示波器环形缓冲，零 React 重渲染
          oscRef.current?.pushFrame(frame);
        },
        onSnapshot: (simSec) => {
          const ts0 = performance.now();
          lastSnapRef.current = simSec;
          if (dockOpenRef.current && dockTabRef.current === 'workbench') {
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

    // ResizeObserver 自动适配分栏展开/折叠与移动端横屏旋转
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
    const renderLoop = () => {
      const frame = client.getLatestFrame();
      const t0 = performance.now();
      scene.syncAndRender(frame);
      const t1 = performance.now();
      hud.render(frame, metaRef.current);
      const t2 = performance.now();
      oscRef.current?.render();
      const t3 = performance.now();
      if (t1 - t0 > perfRef.current.maxSceneMs) perfRef.current.maxSceneMs = t1 - t0;
      if (t2 - t1 > perfRef.current.maxHudMs) perfRef.current.maxHudMs = t2 - t1;
      if (t3 - t2 > perfRef.current.maxOscMs) perfRef.current.maxOscMs = t3 - t2;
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
        return {
          scenarioId: scenarioRef.current,
          cameraMode: cameraRef.current,
          dockOpen: dockOpenRef.current,
          dockTab: dockTabRef.current,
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
          oscSamples: oscRef.current?.getSampleCount() ?? 0,
          longTaskCount: perfRef.current.longTaskCount,
          maxLongTaskMs: perfRef.current.maxLongTaskMs,
          maxSceneMs: Number(perfRef.current.maxSceneMs.toFixed(2)),
          maxHudMs: Number(perfRef.current.maxHudMs.toFixed(2)),
          maxOscMs: Number(perfRef.current.maxOscMs.toFixed(2)),
          maxSnapshotMs: Number(perfRef.current.maxSnapshotMs.toFixed(2)),
          touchControlsVisible: touchVisibleRef.current,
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
      }
    };

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      delete window.__AEROVEC_DEBUG__;
      client.dispose();
      scene.dispose();
      clientRef.current = null;
      sceneRef.current = null;
      hudRef.current = null;
    };
  }, []);

  // 挂载示波器 Canvas（随侧边栏打开/关闭平滑绑定与尺寸监听）
  useEffect(() => {
    const canvas = oscCanvasRef.current;
    if (!dockOpen || !canvas) {
      oscRef.current = null;
      return;
    }
    const osc = new OscilloscopeCanvas(canvas);
    osc.setChannelGroup(oscGroup);
    oscRef.current = osc;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 0 && h > 0) {
          osc.resize(w, h);
        }
      }
    });
    if (canvas.parentElement) {
      ro.observe(canvas.parentElement);
    }

    return () => {
      ro.disconnect();
      if (oscRef.current === osc) {
        oscRef.current = null;
      }
    };
  }, [dockOpen, dockTab]);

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
    hudRef.current?.setTouchControlsActive(touchControlsVisible);
  }, [touchControlsVisible]);

  // 视口变化时自动适配手机/平板默认开启摇杆并在进入紧凑视口时收起侧边栏保持全幅视景
  useEffect(() => {
    const onResize = () => {
      const compactNow = window.innerWidth < 1024 || window.innerHeight < 520;
      if (compactNow) {
        setDockOpen(false);
      }
      if (!touchUserOverridden) {
        setTouchControlsVisible(detectMobileOrTouch());
      }
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [touchUserOverridden]);

  // 切回横屏时重置竖屏提醒关闭标记
  useEffect(() => {
    if (!isPortrait) {
      setPortraitDismissed(false);
    }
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
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [updatePilot, updateGear]);

  const handleScenarioChange = (nextId: ScenarioId) => {
    setScenarioId(nextId);
    setPaused(false);
    setAlert(null);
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

  const handleOpenDockTab = (tab: DockTab) => {
    if (dockOpen && dockTab === tab) {
      setDockOpen(false);
    } else {
      if (tab === 'workbench') {
        setLastSnapshotSimSec(lastSnapRef.current);
      }
      setDockTab(tab);
      setDockOpen(true);
    }
  };

  const totalVehicles = meta?.vehicleIds.length ?? 0;
  const remainingVehicles = Math.max(0, totalVehicles - releasedIds.length);
  const brakeOn = gearCtrl.leftBrakeCmd > 0.1 || gearCtrl.rightBrakeCmd > 0.1;

  return (
    <div className="app-shell">
      {/* 顶部命令栏 */}
      <header className="top-bar">
        <div className="top-group">
          <div className="brand-mark">
            <span className="brand-dot" />
            <span>AeroVec-6DOF</span>
          </div>
          <select
            className="scenario-select"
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

          <div className="seg-group" role="group" aria-label="视角切换">
            {CAMERA_MODES.map((cm) => (
              <button
                key={cm.id}
                type="button"
                data-testid={`cam-${cm.id}`}
                className={`seg-btn ${cameraMode === cm.id ? 'is-active' : ''}`}
                onClick={() => setCameraMode(cm.id)}
              >
                {cm.label}
              </button>
            ))}
          </div>
        </div>

        <div className="top-group">
          <button
            type="button"
            className="top-btn top-btn-fire"
            data-testid="btn-fire-vehicle"
            disabled={remainingVehicles === 0}
            onClick={() => clientRef.current?.releaseVehicle()}
          >
            发射验证弹 ({remainingVehicles}/{totalVehicles})
          </button>
          <button
            type="button"
            className={`top-btn ${gearCtrl.deployed ? 'is-active' : ''}`}
            data-testid="btn-gear"
            onClick={() => updateGear({ deployed: !gearCtrl.deployed })}
          >
            起落架:{gearCtrl.deployed ? '放' : '收'}
          </button>
          <button
            type="button"
            className="top-btn"
            data-testid="btn-pause"
            onClick={handleTogglePause}
          >
            {paused ? '继续' : '暂停'}
          </button>
          <button
            type="button"
            className="top-btn"
            data-testid="btn-reset"
            onClick={handleRestart}
          >
            重置
          </button>
        </div>

        <div className="top-group">
          <button
            type="button"
            className={`top-btn ${touchControlsVisible ? 'is-active' : ''}`}
            data-testid="btn-toggle-joystick"
            onClick={() => {
              setTouchUserOverridden(true);
              setTouchControlsVisible((v) => !v);
            }}
          >
            摇杆
          </button>
          <button
            type="button"
            className={`top-btn ${isFullscreen ? 'is-active' : ''}`}
            data-testid="btn-fullscreen"
            disabled={!fullscreenSupported}
            onClick={() => {
              void toggleFullscreen();
            }}
          >
            {isFullscreen ? '退全屏' : '全屏'}
          </button>
          <button
            type="button"
            className={`top-btn ${hudVisible ? 'is-active' : ''}`}
            data-testid="btn-toggle-hud"
            onClick={() => setHudVisible((v) => !v)}
          >
            HUD
          </button>
          <button
            type="button"
            className={`top-btn ${dockOpen && dockTab === 'controls' ? 'is-active' : ''}`}
            data-testid="btn-tab-controls"
            onClick={() => handleOpenDockTab('controls')}
          >
            飞控
          </button>
          <button
            type="button"
            className={`top-btn ${dockOpen && dockTab === 'oscilloscope' ? 'is-active' : ''}`}
            data-testid="btn-tab-osc"
            onClick={() => handleOpenDockTab('oscilloscope')}
          >
            示波器
          </button>
          <button
            type="button"
            className={`top-btn ${dockOpen && dockTab === 'workbench' ? 'is-active' : ''}`}
            data-testid="btn-tab-workbench"
            onClick={() => handleOpenDockTab('workbench')}
          >
            热重载台
          </button>
        </div>
      </header>

      {/* 主体分栏（3D+HUD 视景与可折叠右侧工作台绝不重叠） */}
      <main className="main-workspace">
        <section className="viewport-stage" ref={viewportRef} data-testid="viewport-stage">
          <div className="three-mount" ref={threeMountRef} />
          <canvas
            className="hud-overlay-canvas"
            ref={hudCanvasRef}
            data-testid="hud-canvas"
          />

          <div className="hotkey-hint">
            W/S 俯仰 · A/D 滚转 · Q/E 偏航 · +/- 油门 · Space 发射 · G 起落架 · 1-4 视角
          </div>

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
                <div className="portrait-prompt-icon" aria-hidden="true">⟲</div>
                <h3>推荐横屏全屏飞行</h3>
                <p>双摇杆矢量飞控、平显 HUD 与实时示波器均按横屏布局设计，建议一键切换横屏全屏操控。</p>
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
                    暂以竖屏继续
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
        </section>

        {dockOpen && (
          <aside className="side-dock" data-testid="side-dock">
            <div className="dock-tabs">
              <button
                type="button"
                className={`dock-tab ${dockTab === 'controls' ? 'is-active' : ''}`}
                onClick={() => setDockTab('controls')}
              >
                飞行操纵
              </button>
              <button
                type="button"
                className={`dock-tab ${dockTab === 'oscilloscope' ? 'is-active' : ''}`}
                onClick={() => setDockTab('oscilloscope')}
              >
                示波器
              </button>
              <button
                type="button"
                className={`dock-tab ${dockTab === 'workbench' ? 'is-active' : ''}`}
                onClick={() => setDockTab('workbench')}
              >
                热重载台
              </button>
              <button
                type="button"
                className="dock-close-btn"
                data-testid="btn-close-dock"
                title="折叠面板"
                onClick={() => setDockOpen(false)}
              >
                »
              </button>
            </div>

            <div className="dock-content">
              {dockTab === 'controls' && (
                <>
                  <div className="scenario-note">
                    <strong>{scenarioDesc.name}</strong>
                    <div>{scenarioDesc.description}</div>
                  </div>

                  <div className="control-card">
                    <span className="panel-section-title">主操纵杆与油门（100Hz 矢量电传）</span>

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
                </>
              )}

              {dockTab === 'workbench' && (
                <FcsWorkbench
                  active={customFcsActive}
                  lastReport={hotReloadReport}
                  watchdogRecoveryCount={watchdogCount}
                  lastSnapshotSimSec={lastSnapshotSimSec}
                  onHotReload={(code, label) => clientRef.current?.hotReloadFcs(code, label)}
                  onResetBaseline={() => clientRef.current?.resetFcs()}
                />
              )}

              {/* 示波器：在“示波器”页签下全高展开；在“飞行操纵”页签下常驻底部同步观测 */}
              {dockTab !== 'workbench' && (
                <div className={`osc-section ${dockTab === 'oscilloscope' ? 'is-expanded' : ''}`}>
                  <div className="osc-header">
                    <span className="panel-section-title">实时多通道示波器</span>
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
            </div>
          </aside>
        )}
      </main>
    </div>
  );
};
