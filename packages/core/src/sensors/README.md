# `packages/core/src/sensors/`

离散传感器总线与追踪传感器分级模型（全部基于确定性 `SeededPRNG`，内核禁用 `Math.random`）。

## 模块清单

- [`SensorBus.ts`](./SensorBus.ts): 偏心 IMU 杆臂加速度解算 `computeEccentricImuAcceleration`（$\vec{a}_{\text{imu}} = \vec{a}_{cg} + \dot{\vec{\omega}}\times\vec{r} + \vec{\omega}\times(\vec{\omega}\times\vec{r})$）与带确定性噪声、延迟环形队列及元信息标签的 `SensorBus`（支持零堆分配 `sampleInPlace` 及 `exportSnapshot`/`importSnapshot`）。
- [`TrackerSensor.ts`](./TrackerSensor.ts): 分级追踪传感器 `TrackerSensorModel`（`T0` 理想视线 / `T1` 天线罩斜率+跟踪限速+确定性噪声 / `T2` 含距离闪烁与信噪比缩放），完整强制执行框架角饱和、最大锁定距离与近距盲区逻辑（支持零堆分配 `measureInPlace` 及 `exportSnapshot`/`importSnapshot`）。
- [`index.ts`](./index.ts): 统一出口。
