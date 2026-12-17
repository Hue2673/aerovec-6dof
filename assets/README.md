# `assets/`

AeroVec-6DOF 模块化 JSON 资产库（全链路 SI 国际单位制、FRD 机体系、统一 `signConventions`，逐表标注 `fidelity` 与 `provenance`）。

## 目录结构

- `aerotables/`：
  - `f16_tp1538_subsonic.json`（`wind_tunnel`：NASA TP-1538 真实亚声速高迎角风洞表，$\alpha \in [-20^\circ, 90^\circ], M \in [0, 0.60]$）
  - `f16_synthetic_supersonic.json`（`synthetic_extension`：三维跨/超声速合成扩展层，$M \in [0.55, 2.0]$）
  - `fa18_harv_nasa.json`（`illustrative`：原 MDC/NASA 风洞表未公开，按已批准方案 A 显式标注示意并配合 NASA TM-107601 公开构型参数生成）
  - `su35_illustrative.json`（`illustrative`：双发外倾 $32^\circ$ 矢量示范战机气动表）
- `engines/`：`f110_aven_parametric.json`、`f404_harv_vanes.json`、`al41f1s_canted.json`、`sr_tvc_motor.json`、`mr_glide_motor.json`
- `airframes/`：`f16_baseline.json`、`fa18_harv_tvc.json`、`su35_illustrative.json`
- `vehicles/`：`generic_sr_tvc_vehicle.json`、`generic_mr_glide_vehicle.json`（通用教学示意超声速验证弹，不对标现实武器型号性能）
- `PROVENANCE_MANIFEST.json`：全资产路径、保真度标签、出处说明与 SHA-256 校验清单。
