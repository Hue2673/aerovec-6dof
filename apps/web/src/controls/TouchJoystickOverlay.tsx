import React, { useEffect, useRef } from 'react';

export interface TouchJoystickOutput {
  readonly throttle?: number;
  readonly yawPedal?: number;
  readonly pitchStick?: number;
  readonly rollStick?: number;
}

export interface TouchJoystickOverlayProps {
  readonly visible: boolean;
  readonly throttle: number;
  readonly pitchStick: number;
  readonly rollStick: number;
  readonly yawPedal: number;
  /** commitUi=false 表示高频拖拽中（零 React 重渲染），commitUi=true 表示抬手提交同步 UI 状态 */
  readonly onControlInput: (patch: TouchJoystickOutput, commitUi?: boolean) => void;
}

interface PadMetrics {
  cx: number;
  cy: number;
  maxR: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function applyDeadzone(v: number, dz = 0.04): number {
  if (Math.abs(v) < dz) return 0;
  const sign = v >= 0 ? 1 : -1;
  return sign * ((Math.abs(v) - dz) / (1 - dz));
}

function measurePad(el: HTMLDivElement): PadMetrics {
  const rect = el.getBoundingClientRect();
  return {
    cx: rect.left + rect.width * 0.5,
    cy: rect.top + rect.height * 0.5,
    maxR: Math.max(24, rect.width * 0.36)
  };
}

/**
 * 移动端 DCS 军工刻度环双摇杆 HUD：
 * - 左杆（油门 + 偏航/前轮转向）：纵向油门 [0, 1] 抬手保持（带 82% A/B 琥珀卡口），横向偏航 [-1, +1] 松手自动回中；
 * - 右杆（俯仰 + 滚转）：纵向俯仰 [-1, +1]（下拉抬头 / 上推低头）与横向滚转 [-1, +1] 松手自动回中；
 * - 单垫严格单指锁定（忽略同垫第二指覆盖）、监听 lostpointercapture 与隐藏自动回中防卡死；
 * - pointerdown 缓存几何尺寸并仅切换 DOM data-active 属性，pointermove 零布局回流、零高频 React 重渲染。
 */
export const TouchJoystickOverlay: React.FC<TouchJoystickOverlayProps> = ({
  visible,
  throttle,
  pitchStick,
  rollStick,
  yawPedal,
  onControlInput
}) => {
  const leftBaseRef = useRef<HTMLDivElement | null>(null);
  const leftKnobRef = useRef<HTMLDivElement | null>(null);
  const leftThrottleLabelRef = useRef<HTMLSpanElement | null>(null);
  const leftPointerIdRef = useRef<number | null>(null);
  const leftMetricsRef = useRef<PadMetrics | null>(null);
  const throttleValRef = useRef<number>(throttle);

  const rightBaseRef = useRef<HTMLDivElement | null>(null);
  const rightKnobRef = useRef<HTMLDivElement | null>(null);
  const rightReadoutRef = useRef<HTMLSpanElement | null>(null);
  const rightPointerIdRef = useRef<number | null>(null);
  const rightMetricsRef = useRef<PadMetrics | null>(null);

  const cbRef = useRef(onControlInput);
  cbRef.current = onControlInput;

  const setKnobTransformWithMaxR = (
    knob: HTMLDivElement | null,
    maxR: number,
    normX: number,
    normY: number
  ) => {
    if (!knob) return;
    const tx = normX * maxR;
    const ty = normY * maxR;
    knob.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0)`;
  };

  const setKnobTransformFromBase = (
    knob: HTMLDivElement | null,
    base: HTMLDivElement | null,
    normX: number,
    normY: number
  ) => {
    if (!knob || !base) return;
    const maxR = Math.max(24, base.clientWidth * 0.36);
    setKnobTransformWithMaxR(knob, maxR, normX, normY);
  };

  useEffect(() => {
    if (!visible) {
      let needsZeroYaw = false;
      let needsZeroStick = false;
      if (leftPointerIdRef.current !== null) {
        leftPointerIdRef.current = null;
        leftMetricsRef.current = null;
        leftBaseRef.current?.removeAttribute('data-active');
        needsZeroYaw = true;
      }
      if (rightPointerIdRef.current !== null) {
        rightPointerIdRef.current = null;
        rightMetricsRef.current = null;
        rightBaseRef.current?.removeAttribute('data-active');
        needsZeroStick = true;
      }
      if (needsZeroYaw || needsZeroStick) {
        cbRef.current(
          {
            ...(needsZeroYaw ? { yawPedal: 0 } : {}),
            ...(needsZeroStick ? { pitchStick: 0, rollStick: 0 } : {})
          },
          true
        );
      }
    }
  }, [visible]);

  useEffect(() => {
    return () => {
      if (leftPointerIdRef.current !== null || rightPointerIdRef.current !== null) {
        leftPointerIdRef.current = null;
        rightPointerIdRef.current = null;
        cbRef.current({ yawPedal: 0, pitchStick: 0, rollStick: 0 }, true);
      }
    };
  }, []);

  useEffect(() => {
    throttleValRef.current = throttle;
    if (leftPointerIdRef.current === null) {
      const normY = 1 - 2 * clamp(throttle, 0, 1);
      setKnobTransformFromBase(leftKnobRef.current, leftBaseRef.current, clamp(yawPedal, -1, 1), normY);
    }
    if (leftThrottleLabelRef.current) {
      const pct = Math.round(throttle * 100);
      leftThrottleLabelRef.current.textContent = `${pct}%${throttle > 0.82 ? ' A/B' : ''}`;
    }
  }, [throttle, yawPedal, visible]);

  useEffect(() => {
    if (rightPointerIdRef.current === null) {
      setKnobTransformFromBase(
        rightKnobRef.current,
        rightBaseRef.current,
        clamp(rollStick, -1, 1),
        clamp(pitchStick, -1, 1)
      );
    }
    if (rightReadoutRef.current) {
      rightReadoutRef.current.textContent = `P ${pitchStick >= 0 ? '+' : ''}${pitchStick.toFixed(2)} R ${rollStick >= 0 ? '+' : ''}${rollStick.toFixed(2)}`;
    }
  }, [pitchStick, rollStick, visible]);

  if (!visible) return null;

  const updateLeftFromClient = (clientX: number, clientY: number) => {
    const metrics = leftMetricsRef.current ?? (leftBaseRef.current ? measurePad(leftBaseRef.current) : null);
    if (!metrics) return;

    const nx = clamp((clientX - metrics.cx) / metrics.maxR, -1, 1);
    const ny = clamp((clientY - metrics.cy) / metrics.maxR, -1, 1);

    const nextThrottle = clamp((1 - ny) * 0.5, 0, 1);
    const nextYaw = applyDeadzone(nx, 0.06);
    throttleValRef.current = nextThrottle;

    setKnobTransformWithMaxR(leftKnobRef.current, metrics.maxR, nx, ny);
    if (leftThrottleLabelRef.current) {
      const pct = Math.round(nextThrottle * 100);
      leftThrottleLabelRef.current.textContent = `${pct}%${nextThrottle > 0.82 ? ' A/B' : ''}`;
    }
    cbRef.current({ throttle: nextThrottle, yawPedal: nextYaw }, false);
  };

  const updateRightFromClient = (clientX: number, clientY: number) => {
    const metrics = rightMetricsRef.current ?? (rightBaseRef.current ? measurePad(rightBaseRef.current) : null);
    if (!metrics) return;

    let nx = (clientX - metrics.cx) / metrics.maxR;
    let ny = (clientY - metrics.cy) / metrics.maxR;
    const mag = Math.hypot(nx, ny);
    if (mag > 1) {
      nx /= mag;
      ny /= mag;
    }

    const nextRoll = applyDeadzone(nx, 0.04);
    const nextPitch = applyDeadzone(ny, 0.04);

    setKnobTransformWithMaxR(rightKnobRef.current, metrics.maxR, nx, ny);
    if (rightReadoutRef.current) {
      rightReadoutRef.current.textContent = `P ${nextPitch >= 0 ? '+' : ''}${nextPitch.toFixed(2)} R ${nextRoll >= 0 ? '+' : ''}${nextRoll.toFixed(2)}`;
    }
    cbRef.current({ pitchStick: nextPitch, rollStick: nextRoll }, false);
  };

  const onLeftDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (leftPointerIdRef.current !== null) return;
    e.stopPropagation();
    leftPointerIdRef.current = e.pointerId;
    leftMetricsRef.current = measurePad(e.currentTarget);
    e.currentTarget.setAttribute('data-active', 'true');
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic pointer events in automated tests
    }
    updateLeftFromClient(e.clientX, e.clientY);
  };

  const onLeftMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (leftPointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    updateLeftFromClient(e.clientX, e.clientY);
  };

  const onLeftUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (leftPointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    const maxR = leftMetricsRef.current?.maxR ?? Math.max(24, (leftBaseRef.current?.clientWidth ?? 112) * 0.36);
    leftPointerIdRef.current = null;
    leftMetricsRef.current = null;
    e.currentTarget.removeAttribute('data-active');
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    const holdY = 1 - 2 * clamp(throttleValRef.current, 0, 1);
    setKnobTransformWithMaxR(leftKnobRef.current, maxR, 0, holdY);
    cbRef.current({ throttle: throttleValRef.current, yawPedal: 0 }, true);
  };

  const onRightDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (rightPointerIdRef.current !== null) return;
    e.stopPropagation();
    rightPointerIdRef.current = e.pointerId;
    rightMetricsRef.current = measurePad(e.currentTarget);
    e.currentTarget.setAttribute('data-active', 'true');
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    updateRightFromClient(e.clientX, e.clientY);
  };

  const onRightMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (rightPointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    updateRightFromClient(e.clientX, e.clientY);
  };

  const onRightUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (rightPointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    const maxR = rightMetricsRef.current?.maxR ?? Math.max(24, (rightBaseRef.current?.clientWidth ?? 112) * 0.36);
    rightPointerIdRef.current = null;
    rightMetricsRef.current = null;
    e.currentTarget.removeAttribute('data-active');
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    setKnobTransformWithMaxR(rightKnobRef.current, maxR, 0, 0);
    if (rightReadoutRef.current) {
      rightReadoutRef.current.textContent = 'P +0.00 R +0.00';
    }
    cbRef.current({ pitchStick: 0, rollStick: 0 }, true);
  };

  return (
    <div className="touch-joystick-layer" data-testid="touch-joystick-layer">
      {/* 左杆：油门（保持）+ 偏航（回中） */}
      <div className="joystick-cluster joystick-left">
        <div className="joystick-caption">
          <span>THR / YAW</span>
          <span className="joystick-readout" ref={leftThrottleLabelRef}>
            {Math.round(throttle * 100)}%
          </span>
        </div>
        <div
          ref={leftBaseRef}
          className="joystick-pad joystick-pad-throttle"
          data-testid="joystick-left"
          role="slider"
          aria-label="左摇杆：油门与偏航"
          aria-valuenow={Math.round(throttle * 100)}
          onPointerDown={onLeftDown}
          onPointerMove={onLeftMove}
          onPointerUp={onLeftUp}
          onPointerCancel={onLeftUp}
          onLostPointerCapture={onLeftUp}
        >
          <div className="joystick-ring-inner" />
          <div className="joystick-cross-h" />
          <div className="joystick-cross-v" />
          <div className="joystick-ab-detent" title="82% 加力阈值" />
          <span className="axis-tag axis-top">A/B</span>
          <span className="axis-tag axis-bottom">IDLE</span>
          <span className="axis-tag axis-left">L</span>
          <span className="axis-tag axis-right">R</span>
          <div ref={leftKnobRef} className="joystick-knob joystick-knob-left" />
        </div>
      </div>

      {/* 右杆：俯仰（下拉抬头）+ 滚转（左右压杆），松手回中 */}
      <div className="joystick-cluster joystick-right">
        <div className="joystick-caption">
          <span>STICK</span>
          <span className="joystick-readout" ref={rightReadoutRef}>
            P +0.00 R +0.00
          </span>
        </div>
        <div
          ref={rightBaseRef}
          className="joystick-pad"
          data-testid="joystick-right"
          role="slider"
          aria-label="右摇杆：俯仰与滚转"
          aria-valuenow={Math.round(pitchStick * 100)}
          onPointerDown={onRightDown}
          onPointerMove={onRightMove}
          onPointerUp={onRightUp}
          onPointerCancel={onRightUp}
          onLostPointerCapture={onRightUp}
        >
          <div className="joystick-ring-inner" />
          <div className="joystick-cross-h" />
          <div className="joystick-cross-v" />
          <span className="axis-tag axis-top">DN</span>
          <span className="axis-tag axis-bottom">UP</span>
          <span className="axis-tag axis-left">L</span>
          <span className="axis-tag axis-right">R</span>
          <div ref={rightKnobRef} className="joystick-knob joystick-knob-right" />
        </div>
      </div>
    </div>
  );
};
