# `@aerovec/core`

AeroVec-6DOF 的零 DOM 依赖纯 TypeScript 6-DOF 物理、环境、推进与控制内核。

## 核心约定

- **单位制**：全链路 SI 国际单位制（m, kg, s, N, rad）。
- **坐标系**：机体系 FRD（X 向前、Y 向右、Z 向下），世界系 NED（X 正北、Y 正东、Z 向下，平地球非旋转假设，海拔 $h = -D$）。
- **符号消歧**：姿态四元数 $\mathfrak{q} = [q_0, q_1, q_2, q_3]$（标量在前），机体系速度 $\vec{v}_b = [u, v, w]$，机体系角速度 $\vec{\omega}_b = [p, q, r]$。
- **零堆分配热路径**：数学运算、插值、质量合成与 RK4 积分均在预分配 `Float64Array` 上原地执行；内核禁用 `Math.random`。

## 阶段 1 至阶段 2d 模块说明

- `src/math/`：预分配 `Vec3` / `Mat3` / `Quat` 原地运算、FRD/NED/Wind 变换、Hunt 区间缓存插值、32 位 Mulberry32 `SeededPRNG`（配缓存 Box-Muller 标准正态采样与 `getState`/`setState` 快照恢复；非 `xoshiro256**/splitmix64`）与预分配工作区 RK4。
- `src/atmosphere/`：ISA 1976 标准大气（几何高度转位势高度 $H = R_e h / (R_e + h)$）、可配置重力模型与 MIL-F-8785C 连续 Dryden 成形滤波器。
- `src/mass/`：多部件质量合成、平行轴定理、完整对称 $3 \times 3$ 惯量张量（含 $I_{xz}$）与空箱 $C^1$ 平滑质量流量截止。
- `src/dynamics/`：6-DOF 刚体与 Thomson 变质量动力学核（含火箭射流阻尼、转子陀螺与加速反扭）以及连续/解析指数离散作动器。
- `src/aero/`：内侧过渡带凸组合气动引擎（`AeroEngine`）、耦合风洞表（`CoupledTableModel`）、表外平板/条带兜底（`PostStallFallback`）、三维解析超声速与完整 Jorgensen/Nielsen 细长体模型（`AnalyticalSupersonic`）、McCormick 地面效应（`GroundEffect`）与外挂阻力（`StoreDrag`）。
- `src/propulsion/`：`F_gross`/`mdot_air` 分离涡扇（`TurbofanEngine`，含进气口冲压阻力、畸变、非线性 Spool-up、离散加力点火、转子陀螺与加速反扭）、通用多轴铰接矢量喷口（`TvcNozzle`，含外倾 $32^\circ$ 双发单平面与圆锥限幅）、高空背压固体火箭（`SolidRocketMotor`）及燃气舵（`JetVanes`，含固有损失、$20^\circ$ 失速与熄火强制清零）。
- `src/schema/`：完整模块化 JSON 资产 Zod 强类型 Schema（气动表、涡扇/固体火箭发动机、战机整机、通用示意验证弹）、刚性门禁校验（连续作动器 $\tau \ge 4\Delta t$ 与松弛长度轮胎 $V_{\max}\Delta t_{\text{sub}} / L < 2$）及零分配物理内核实例化桥接器（`AssetLoader`）。
- `src/gear/`：多支柱油气缓冲起落架（`LandingGearSystem`，压缩/回弹非对称液压阻尼、末段防撞块、精确轮底接触几何）、松弛长度 + 低速刷毛静摩擦轮胎（`RelaxationTire`，摩阻椭圆限幅、前轮转向与左/右差动刹车）及 200Hz 步边界判定 + 接地期间整机 $N \times 200\text{Hz}$ 固定子步长耦合推进器（`GroundContactRunner`）。
- `src/tools/`：Newton/Levenberg-Marquardt 配平器（`Trimmer`）、有限差分线性化器（`Linearizer`）及 Francis 双步 QR 实矩阵特征值与单边 Jacobi SVD 奇异值/秩求解器（`DenseLinAlg`）。
- `src/fixtures/nasa_tm218675/`：NASA/TM-2015-218675 6-DOF 外部基准夹具配置。
- `src/fixtures/stevens_lewis/`：Stevens & Lewis F-16 独立外部基准夹具（SI 国际单位制，用于配平与模态特征值核验）。

## 阶段 3 模块与子路径导出说明

为保持 `phys-lock-v1` 对 `src/index.ts` 的只读锁定，阶段 3 模块通过 `package.json` 子路径导出提供给上层应用与测试：

- `@aerovec/core/sensors`（`src/sensors/`）：偏心 IMU 与延迟队列传感器总线（`SensorBus`，含零分配 `sampleInPlace` 与 `exportSnapshot`/`importSnapshot`）及 `T0`/`T1`/`T2` 分级追踪传感器（`TrackerSensorModel`，含 `measureInPlace` 与状态快照）。
- `@aerovec/core/fcs`（`src/fcs/`）：100Hz 战机矢量飞控（`FighterTvcFcs`，原地高斯消元零分配控制分配与 5 模式状态快照）、200Hz 验证弹三回路自驾（`ThreeLoopAutopilot`，基于 `(positionM - cgM) × forceAxis` 动态推导燃气舵极性）及多阶段教学制导律（`VehicleGuidance`）。
- `@aerovec/core/world`（`src/world/`）：400Hz 多速率仿真世界（`SimulationWorld`，100Hz/200Hz 传感器闭环、精确滑轨离轨运动学、相对跑道平面 AGL 高度、1 Hz 完整世界状态 `exportSnapshot`/`importSnapshot`）与零分配步内三次 Hermite CPA 求解器（`solveCubicHermiteCPAInPlace`）。
