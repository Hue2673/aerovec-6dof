# AeroVec-6DOF

面向 Web 网页端与 Capacitor 离线本地 Android App 的大气层内矢量战斗机与超声速飞行器 6-DOF 物理及飞控仿真平台。

## 目录结构

- `packages/core/`：零 DOM 依赖纯 TypeScript 物理与控制内核（全链路 SI 国际单位制 + FRD 机体系 + NED 世界系，热路径预分配 `Float64Array` 原地运算）。
- `assets/`：模块化 JSON 资产库（阶段 2d 生成并经 `phys-lock-v1` 锁定）。
- `scripts/gen-assets/`：可复现合成扩展数据生成脚本（阶段 2d）。
- `apps/web/`：Vite + React + Three.js + Canvas HUD + CodeMirror 6 + Capacitor 前端应用（阶段 4 / 5）。

## 常用命令

```bash
npm run typecheck
npm run test:phase1
npm run test:phase3
npm test
```
