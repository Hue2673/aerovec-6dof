# `packages/core/src/world/`

400Hz 多速率主时钟仿真世界、挂载分离动力学与三次 Hermite 最近接近点（CPA）求解器。

## 模块清单

- [`HermiteCPA.ts`](./HermiteCPA.ts): 步内三次 Hermite 矢量曲线构造与 16 区间初筛 + 解析牛顿-二分混合 CPA 求解器 `solveCubicHermiteCPA` 与零堆分配原地版 `solveCubicHermiteCPAInPlace`（精度 $< 10^{-12}\text{ m}$）。
- [`SimulationWorld.ts`](./SimulationWorld.ts): 多速率仿真引擎（400Hz 主时钟调度 400Hz 验证弹与 200Hz 战机；100Hz/200Hz 离散 `SensorBus` 观测闭环；接地自动切换 $N\times 200\text{Hz}$ 固定子步长与相对跑道平面 AGL 高度；严格连续/离散状态分离与 ZOH；挂点质量与外挂阻力剥离、$\vec{\omega}\times\vec{r}$ 杆臂分离速度继承与相对滑轨精确离轨约束；确定性 Dryden 湍流；1 Hz 完整世界状态 `exportSnapshot`/`importSnapshot`；零堆分配运行时遥测视图 `getFighterRuntimeView`/`getVehicleRuntimeView`/`getTargetRuntimeView`、起落架控制 `setFighterGearControl` 及 100Hz 自定义飞控热重载钩子 `setFighterFcsOverride`）。
- [`index.ts`](./index.ts): 统一出口。
