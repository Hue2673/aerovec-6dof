# `apps/web/` — AeroVec-6DOF Web 仿真前端与飞控热重载工作台

基于 Vite + React 19 + Three.js + Canvas 2D + CodeMirror 6 + `sucrase` 构建的 6-DOF 矢量飞控在线仿真前端，完整对接 `@aerovec/core`（含 `./sensors`、`./fcs`、`./world` 子路径导出）与仓库根目录 14 个模块化 SI/FRD JSON 资产。

## 模块结构

- [`src/scenarios/assetCatalog.ts`](./src/scenarios/assetCatalog.ts): 打包导入 14 个 JSON 资产与出处清单，提供 5 套确定性仿真场景（F-16 巡航挂弹、F-16 跑道起飞、F-16 超声速合成层、F/A-18 HARV 过失速、Su-35 外倾 32° 矢量 + 中距高抛弹）及 `buildWorldForScenario()` 工厂。
- [`src/worker/simProtocol.ts`](./src/worker/simProtocol.ts): 零拷贝 Transferable `ArrayBuffer`（`Float64Array`）双缓冲遥测帧布局（不依赖 COOP/COEP `SharedArrayBuffer`）、1 Hz 完整快照消息与控制/热重载指令协议。
- [`src/worker/fcsSandbox.ts`](./src/worker/fcsSandbox.ts): 基于 `sucrase` 的即时 TS/JS 转译器与受限参数工厂沙盒（输入状态裁剪、敏感全局遮蔽、输出双层限幅及预设模板）。
- [`src/worker/simWorker.ts`](./src/worker/simWorker.ts): ES Module Web Worker 物理主循环（`performance.now()` 累加器驱动 400Hz `SimulationWorld`、单帧步数/耗时上限与保护性慢放、1 Hz `exportSnapshot()` 与 ping-pong 双缓冲）。
- [`src/worker/simClient.ts`](./src/worker/simClient.ts): 主线程双缓冲回收、`document.visibilitychange` 后台挂起与心跳看门狗（死循环超时立即 `terminate()`、重建 Worker 与实体后 `importSnapshot()` 恢复现场并回退内置标杆飞控）。
- [`src/render/FlightScene.ts`](./src/render/FlightScene.ts): 浮动原点 Three.js 3D 视景同步层（纯 NED/FRD → Three.js Y-up `[E, -D, -N]` 与四元数 `(q2, -q3, -q1, q0)` 正交转换，驱动三型战机舵面、外倾 32°/全向矢量喷口、尾焰、挂弹分离与尾迹，支持追尾/座舱/轨道/弹体四视角）。
- [`src/hud/HudCanvas.ts`](./src/hud/HudCanvas.ts): 绕过 React 60Hz 重渲染的原生 Canvas 2D 平显 HUD（俯仰梯、FPM、空速/马赫/高度/过载/迎角/侧滑、TVC 矢量指示、燃油挂弹状态及 `SYNTHETIC`/`ILLUSTRATIVE` 保真度徽标）。
- [`src/hud/OscilloscopeCanvas.ts`](./src/hud/OscilloscopeCanvas.ts): 零分配环形缓冲多通道示波器（迎角过载 / 三轴角速率 / 舵面与 TVC / 气动分项账本 `w`、表系数与兜底系数，含逐样本保真度来源色带）。
- [`src/editor/FcsWorkbench.tsx`](./src/editor/FcsWorkbench.tsx): CodeMirror 6（One Dark + TS/JS 语法高亮）在线飞控热重载台，支持预设模板、无重置热重载、行号诊断与一键死循环看门狗压测。
- [`src/controls/TouchJoystickOverlay.tsx`](./src/controls/TouchJoystickOverlay.tsx) & [`src/controls/useFullscreenLandscape.ts`](./src/controls/useFullscreenLandscape.ts): 移动端多点触控双摇杆（左杆油门保持 + 偏航回中、右杆俯仰滚转回中，并与 HUD 安全区自动避让）及一键全屏与默认横屏锁定支持。
