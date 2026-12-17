# `apps/web/src/controls/`

移动端双摇杆触控操纵与全屏横屏适配模块。

## 模块清单

- [`TouchJoystickOverlay.tsx`](./TouchJoystickOverlay.tsx): 独立多点触控（`PointerEvent` + `setPointerCapture`）双摇杆 HUD：
  - 左杆：纵向油门（`0–100%`，带 82% 加力刻度，抬手保持推力），横向偏航与前轮转向（`[-1, +1]`，松手自动回中）。
  - 右杆：纵向俯仰（下拉抬头、上推低头）与横向滚转（松手自动回中），采用直接 DOM `translate3d` 更新，不触发 60Hz React 重渲染。
- [`useFullscreenLandscape.ts`](./useFullscreenLandscape.ts): 全屏切换（FullScreen API + WebKit 兼容回退）、默认横屏锁定（`screen.orientation.lock('landscape')`）及竖屏实时检测钩子。
