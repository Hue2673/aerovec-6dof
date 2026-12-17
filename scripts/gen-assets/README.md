# `scripts/gen-assets/`

AeroVec-6DOF 确定性资产生成与风洞表转录脚本目录（零随机数，可完整复现）。

## 文件说明

- `parse_tp1538.py`：纯 Python（标准库 + `numpy`）HDF5 v0 解析器，校验 `isrlab/F16Model.jl`（MIT License）`F16AeroData.h5` 的 SHA-256（`b9ac8d21cfb749c0e9897766d5f7b3cdcfdafc86ef8e948c064aafdc2e453f07`），转录 NASA TP-1538 完整 $\alpha \in [-20^\circ, +90^\circ]$ 风洞表并转换至 SI + FRD + 平台统一 `signConventions`。
- `generate_all.py`：一键生成全部 14 个模块化 JSON 资产（4 套气动表、5 套发动机、3 套战机、2 套通用示意超声速验证弹）及来源校验清单 `assets/PROVENANCE_MANIFEST.json`。

## 复现方式

```bash
python3 scripts/gen-assets/generate_all.py
```
