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
  readonly onControlInput: (patch: TouchJoystickOutput) => void;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function applyDeadzone(v: number, dz = 0.04): number {
  if (Math.abs(v) < dz) return 0;
  const sign = v >= 0 ? 1 : -1;
  return sign * ((Math.abs(v) - dz) / (1 - dz));
}

/**
 * 移动端触控双摇杆 HUD：
 * - 左杆（油门 + 偏航/前轮转向）：纵向油门 [0, 1] 抬手保持（带 82% 加力刻度），横向偏航 [-1, +1] 松手自动回中；
 * - 右杆（俯仰 + 滚转）：纵向俯仰 [-1, +1]（下拉抬头 / 上推低头）与横向滚转 [-1, +1] 松手自动回中；
 * - 使用独立 PointerId 捕获支持双手多点触控，直接操作 DOM transform 零高频 React 重渲染。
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
  const throttleValRef = useRef<number>(throttle);

  const rightBaseRef = useRef<HTMLDivElement | null>(null);
  const rightKnobRef = useRef<HTMLDivElement | null>(null);
  const rightReadoutRef = useRef<HTMLSpanElement | null>(null);
  const rightPointerIdRef = useRef<number | null>(null);

  const cbRef = useRef(onControlInput);
  cbRef.current = onControlInput;

  const setKnobTransform = (
    knob: HTMLDivElement | null,
    base: HTMLDivElement | null,
    normX: number,
    normY: number
  ) => {
    if (!knob || !base) return;
    const maxR = Math.max(24, base.clientWidth * 0.36);
    const tx = normX * maxR;
    const ty = normY * maxR;
    knob.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0)`;
  };

  // 当外部（滑块/场景重置/键盘）更新油门或杆量时同步摇杆球位置
  useEffect(() => {
    throttleValRef.current = throttle;
    if (leftPointerIdRef.current === null) {
      // throttle 1 -> top (-1), throttle 0 -> bottom (+1)
      const normY = 1 - 2 * clamp(throttle, 0, 1);
      setKnobTransform(leftKnobRef.current, leftBaseRef.current, clamp(yawPedal, -1, 1), normY);
    }
    if (leftThrottleLabelRef.current) {
      const pct = Math.round(throttle * 100);
      leftThrottleLabelRef.current.textContent = `${pct}%${throttle > 0.82 ? ' A/B' : ''}`;
    }
  }, [throttle, yawPedal, visible]);

  useEffect(() => {
    if (rightPointerIdRef.current === null) {
      // pitchStick +1 (pull nose up) -> down (+1); rollStick +1 -> right (+1)
      setKnobTransform(
        rightKnobRef.current,
        rightBaseRef.current,
        clamp(rollStick, -1, 1),
        clamp(pitchStick, -1, 1)
      );
    }
    if (rightReadoutRef.current) {
      rightReadoutRef.current.textContent = `P ${pitchStick >= 0 ? '+' : ''}${pitchStick.toFixed(2)} · R ${rollStick >= 0 ? '+' : ''}${rollStick.toFixed(2)}`;
    }
  }, [pitchStick, rollStick, visible]);

  if (!visible) return null;

  const updateLeftFromClient = (clientX: number, clientY: number) => {
    const base = leftBaseRef.current;
    if (!base) return;
    const rect = base.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const maxR = Math.max(24, rect.width * 0.36);

    const nx = clamp((clientX - cx) / maxR, -1, 1);
    const ny = clamp((clientY - cy) / maxR, -1, 1);

    const nextThrottle = clamp((1 - ny) * 0.5, 0, 1);
    const nextYaw = applyDeadzone(nx, 0.06);
    throttleValRef.current = nextThrottle;

    setKnobTransform(leftKnobRef.current, base, nx, ny);
    if (leftThrottleLabelRef.current) {
      const pct = Math.round(nextThrottle * 100);
      leftThrottleLabelRef.current.textContent = `${pct}%${nextThrottle > 0.82 ? ' A/B' : ''}`;
    }
    cbRef.current({ throttle: nextThrottle, yawPedal: nextYaw });
  };

  const updateRightFromClient = (clientX: number, clientY: number) => {
    const base = rightBaseRef.current;
    if (!base) return;
    const rect = base.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const maxR = Math.max(24, rect.width * 0.36);

    let nx = (clientX - cx) / maxR;
    let ny = (clientY - cy) / maxR;
    const mag = Math.hypot(nx, ny);
    if (mag > 1) {
      nx /= mag;
      ny /= mag;
    }

    const nextRoll = applyDeadzone(nx, 0.04);
    // 真实战机驾驶杆方向：下拉 (+ny) 为拉杆抬头 (+pitchStick)，上推 (-ny) 为推杆低头 (-pitchStick)
    const nextPitch = applyDeadzone(ny, 0.04);

    setKnobTransform(rightKnobRef.current, base, nx, ny);
    if (rightReadoutRef.current) {
      rightReadoutRef.current.textContent = `P ${nextPitch >= 0 ? '+' : ''}${nextPitch.toFixed(2)} · R ${nextRoll >= 0 ? '+' : ''}${nextRoll.toFixed(2)}`;
    }
    cbRef.current({ pitchStick: nextPitch, rollStick: nextRoll });
  };

  const onLeftDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    leftPointerIdRef.current = e.pointerId;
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
    leftPointerIdRef.current = null;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    // 油门保持当前推力，偏航自动回中
    const holdY = 1 - 2 * clamp(throttleValRef.current, 0, 1);
    setKnobTransform(leftKnobRef.current, leftBaseRef.current, 0, holdY);
    cbRef.current({ yawPedal: 0 });
  };

  const onRightDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    rightPointerIdRef.current = e.pointerId;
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
    rightPointerIdRef.current = null;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    // 俯仰与滚转松手自动回中
    setKnobTransform(rightKnobRef.current, rightBaseRef.current, 0, 0);
    if (rightReadoutRef.current) {
      rightReadoutRef.current.textContent = 'P +0.00 · R +0.00';
    }
    cbRef.current({ pitchStick: 0, rollStick: 0 });
  };

  return (
    <div className="touch-joystick-layer" data-testid="touch-joystick-layer">
      {/* 左杆：油门（保持）+ 偏航（回中） */}
      <div className="joystick-cluster joystick-left">
        <div className="joystick-caption">
          <span>油门 / 偏航</span>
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
        >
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
          <span>俯仰 / 滚转</span>
          <span className="joystick-readout" ref={rightReadoutRef}>
            P +0.00 · R +0.00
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
        >
          <div className="joystick-cross-h" />
          <div className="joystick-cross-v" />
          <span className="axis-tag axis-top">推低头</span>
          <span className="axis-tag axis-bottom">拉抬头</span>
          <span className="axis-tag axis-left">左滚</span>
          <span className="axis-tag axis-right">右滚</span>
          <div ref={rightKnobRef} className="joystick-knob joystick-knob-right" />
        </div>
      </div>
    </div>
  );
};
