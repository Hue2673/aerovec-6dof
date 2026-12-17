# `packages/core/src/fcs/`

物理与控制严格解耦的离散飞控、控制分配器与超声速验证弹制导/自驾模块。

## 模块清单

- [`FighterTvcFcs.ts`](./FighterTvcFcs.ts): 100Hz 离散 ZOH 战机矢量飞控。包含动压增益调度 $N_z/q$ PI 跟踪律、迎角与过载包线保护、实时数值喷口控制效能矩阵 $B_{\text{tvc}}$ 原地零堆分配加权阻尼最小二乘分配器（兼容 3D 全向喷口与外倾 $32^\circ$ 秩-2 单平面双喷口），`normal` / `envelope_off` / `post_stall` / `spin_entry` / `spin_recovery` 5 种模式及 `exportSnapshot`/`importSnapshot`。
- [`ThreeLoopAutopilot.ts`](./ThreeLoopAutopilot.ts): 200Hz 离散 ZOH 验证弹三回路加速度自动驾驶仪。按瞬时动压、马赫数、变质量惯量及火箭推力在线解析整定三回路增益，结合真实 `(positionM - cgM) × forceAxis` 符号动态推导燃气舵俯仰/偏航/差动滚转混控极性，支持零堆分配热路径与 `exportSnapshot`/`importSnapshot`。
- [`VehicleGuidance.ts`](./VehicleGuidance.ts): 通用教学制导律（`direct_apn` 三维增广比例导引、`loft_then_apn` 中段能量管理高抛 + 末段滑翔 APN，均带 $t_{\text{go}}$ 末段指令冻结与重力补偿，支持零堆分配 `computeInPlace` 与 `exportSnapshot`/`importSnapshot`）。
- [`index.ts`](./index.ts): 统一出口。
