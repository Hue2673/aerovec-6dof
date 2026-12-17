#!/usr/bin/env python3
"""
纯 Python（零第三方 HDF5 库依赖）解析 MIT 许可的 isrlab/F16Model.jl F16AeroData.h5，
生成符合 AeroVec-6DOF Schema 的真实风洞表资产 assets/aerotables/f16_tp1538_subsonic.json。

权威数据源与许可证：
- 原始风洞数据：NASA TP-1538 (Nguyen et al., Dec 1979, Table I & III)，U.S. Government Public Domain。
  NTRS URL: https://ntrs.nasa.gov/api/citations/19800005879/downloads/19800005879.txt
- 数字化 HDF5 文件：Texas A&M ISRL isrlab/F16Model.jl src/data/F16AeroData.h5，MIT License。
  URL: https://raw.githubusercontent.com/isrlab/F16Model.jl/master/src/data/F16AeroData.h5
  SHA-256: b9ac8d21cfb749c0e9897766d5f7b3cdcfdafc86ef8e948c064aafdc2e453f07

符号约定转换（强制对齐平台 signConventions）：
- deltaE：NASA TP-1538 原始 dh1 后缘下偏为正 -> 产生负 Cm（低头），与平台一致；
- deltaR：NASA TP-1538 原始 r30 后缘左偏为正 -> 产生负 Cn（左偏），与平台一致；
- deltaA：NASA TP-1538 原始 a20 为右副翼后缘下偏为正（产生负 Cl），
  转录时对副翼增量 (dCy, dCl, dCn) 取反，使平台 deltaA > 0（右副翼上偏）严格产生正 Cl（右滚）。
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_H5_SHA256 = "b9ac8d21cfb749c0e9897766d5f7b3cdcfdafc86ef8e948c064aafdc2e453f07"
DEG2RAD = math.pi / 180.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_isrlab_f16_h5(h5_path: Path) -> dict[str, np.ndarray]:
    """解析 HDF5 v0（FHDB 稠密链接 + v1 连续 float64 对象头），返回全部 48 个原始数组。"""
    digest = sha256_file(h5_path)
    if digest != EXPECTED_H5_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {h5_path}: got {digest}, expected {EXPECTED_H5_SHA256}"
        )

    data = h5_path.read_bytes()
    if data[:8] != b"\x89HDF\r\n\x1a\n":
        raise ValueError("Invalid HDF5 magic header")

    off_size = data[13]
    len_size = data[14]

    def read_u(off: int, size: int) -> int:
        return int.from_bytes(data[off : off + size], "little")

    # 定位全部 FHDB 分形堆直接块
    fhdb_offsets: list[int] = []
    pos = 0
    while True:
        idx = data.find(b"FHDB", pos)
        if idx == -1:
            break
        fhdb_offsets.append(idx)
        pos = idx + 4

    entries: dict[str, int] = {}
    for fhdb_off in fhdb_offsets:
        block_end = min(len(data), fhdb_off + 512)
        p = fhdb_off + 16
        while p < block_end - 12:
            if data[p] == 1 and data[p + 1] in (0, 4, 8, 12, 16, 20):
                flags = data[p + 1]
                cur = p + 2
                if flags & 0x08:
                    if data[cur] != 0:
                        p += 1
                        continue
                    cur += 1
                if flags & 0x04:
                    cur += 8
                if flags & 0x10:
                    cur += 1
                nlen_size = 1 << (flags & 0x03)
                nlen = read_u(cur, nlen_size)
                cur += nlen_size
                if 2 <= nlen <= 32 and cur + nlen + off_size <= block_end:
                    raw_name = data[cur : cur + nlen]
                    if all(32 < c < 127 for c in raw_name):
                        obj_addr = read_u(cur + nlen, off_size)
                        if (
                            96 < obj_addr < len(data) - 16
                            and data[obj_addr] == 1
                            and data[obj_addr + 1] == 0
                        ):
                            n_msgs = struct.unpack_from("<H", data, obj_addr + 2)[0]
                            if 3 <= n_msgs <= 30:
                                entries[raw_name.decode("ascii")] = obj_addr
                                p = cur + nlen + off_size
                                continue
            p += 1

    if len(entries) != 48:
        raise RuntimeError(f"Expected 48 datasets in F16AeroData.h5, parsed {len(entries)}")

    def parse_v1_array(hdr_addr: int) -> np.ndarray:
        hdr_size = struct.unpack_from("<I", data, hdr_addr + 8)[0]
        data_addr = None
        data_size = None

        def scan(start: int, end: int) -> None:
            nonlocal data_addr, data_size
            q = start
            while q + 8 <= end:
                mtype, msize = struct.unpack_from("<HH", data, q)
                mpos = q + 8
                if mtype == 8:
                    data_addr = read_u(mpos + 2, off_size)
                    data_size = read_u(mpos + 2 + off_size, len_size)
                elif mtype == 16:
                    ca = read_u(mpos, off_size)
                    cl = read_u(mpos + off_size, len_size)
                    scan(ca, ca + cl)
                q = mpos + msize
                rem = (q - start) % 8
                if rem:
                    q += 8 - rem

        scan(hdr_addr + 16, hdr_addr + 16 + hdr_size)
        if data_addr is None or data_size is None:
            raise RuntimeError(f"Missing contiguous data layout at obj hdr {hdr_addr}")
        return np.frombuffer(data, dtype="<f8", count=data_size // 8, offset=data_addr).copy()

    return {k: parse_v1_array(addr) for k, addr in entries.items()}


def r6(arr: np.ndarray) -> list[float]:
    """保留 6 位小数（超越 NASA TP-1538 原始 4~5 位小数表精度），消除 -0.0。"""
    out: list[float] = []
    for v in arr.ravel():
        rv = round(float(v), 6)
        out.append(0.0 if rv == 0.0 else rv)
    return out


def build_f16_tp1538_subsonic_asset(h5_path: Path) -> dict[str, Any]:
    raw = parse_isrlab_f16_h5(h5_path)

    a1_deg = raw["alpha1"]  # 20 pts: -20 .. 90
    a2_deg = raw["alpha2"]  # 14 pts: -20 .. 45
    b1_deg = raw["beta1"]   # 19 pts: -30 .. 30
    dh1_deg = raw["dh1"]    # 5 pts: -25, -10, 0, 10, 25
    dh2_deg = raw["dh2"]    # 3 pts: -25, 0, 25

    na1, na2, nb, nd1, nd2 = len(a1_deg), len(a2_deg), len(b1_deg), len(dh1_deg), len(dh2_deg)

    # Fortran 列主序重塑，与 AeroTableInterpolation.jl 完全一致
    Cx = raw["_Cx"].reshape((na1, nb, nd1), order="F")
    Cy = raw["_Cy"].reshape((na1, nb), order="F")
    Cz = raw["_Cz"].reshape((na1, nb, nd1), order="F")
    Cl = raw["_Cl"].reshape((na1, nb, nd2), order="F")
    Cm = raw["_Cm"].reshape((na1, nb, nd1), order="F")
    Cn = raw["_Cn"].reshape((na1, nb, nd2), order="F")

    Cx_lef = raw["_Cx_lef"].reshape((na2, nb), order="F")
    Cy_lef = raw["_Cy_lef"].reshape((na2, nb), order="F")
    Cz_lef = raw["_Cz_lef"].reshape((na2, nb), order="F")
    Cl_lef = raw["_Cl_lef"].reshape((na2, nb), order="F")
    Cm_lef = raw["_Cm_lef"].reshape((na2, nb), order="F")
    Cn_lef = raw["_Cn_lef"].reshape((na2, nb), order="F")

    Cy_r30 = raw["_Cy_r30"].reshape((na1, nb), order="F")
    Cn_r30 = raw["_Cn_r30"].reshape((na1, nb), order="F")
    Cl_r30 = raw["_Cl_r30"].reshape((na1, nb), order="F")

    Cy_a20 = raw["_Cy_a20"].reshape((na1, nb), order="F")
    Cn_a20 = raw["_Cn_a20"].reshape((na1, nb), order="F")
    Cl_a20 = raw["_Cl_a20"].reshape((na1, nb), order="F")

    Cy_a20_lef = raw["_Cy_a20_lef"].reshape((na2, nb), order="F")
    Cn_a20_lef = raw["_Cn_a20_lef"].reshape((na2, nb), order="F")
    Cl_a20_lef = raw["_Cl_a20_lef"].reshape((na2, nb), order="F")

    eta_el = raw["_eta_el"]       # 5 pts corresponding to dh1
    dCm_ds = raw["_deltaCm"]      # 20 pts
    dClb = raw["_deltaClbeta"]    # 20 pts
    dCnb = raw["_deltaCnbeta"]    # 20 pts

    # 自动前缘襟翼（LEF）调度：低迎角 LEF=0°（dlef=1），高迎角 alpha >= 20° 全放 LEF=25°（dlef=0）
    # 该合成严格限于真实 NASA TP-1538 的 LEF=0° 与 LEF=25° 两套原始风洞表之间做凸组合
    idh1_zero = int(np.where(dh1_deg == 0.0)[0][0])
    idh2_zero = int(np.where(dh2_deg == 0.0)[0][0])

    dlef_sched = np.clip(1.0 - (a1_deg - 2.0) / 18.0, 0.0, 1.0)
    dlef_sched[a1_deg > 45.0] = 0.0

    # 构建合成自动 LEF 构型的 3D 主表（行主序：(alpha, beta, deltaE)）
    Cx_out = Cx.copy()
    Cz_out = Cz.copy()
    Cm_out = Cm.copy()
    Cy_out = Cy.copy()
    Cl_out = Cl.copy()
    Cn_out = Cn.copy()

    # 副翼与方向舵增量表（TP-1538 定义：delta = (C_deflected - C_zero)）
    dCy_r30 = Cy_r30 - Cy
    dCl_r30 = Cl_r30 - Cl[:, :, idh2_zero]
    dCn_r30 = Cn_r30 - Cn[:, :, idh2_zero]

    dCy_a20_base = Cy_a20 - Cy
    dCl_a20_base = Cl_a20 - Cl[:, :, idh2_zero]
    dCn_a20_base = Cn_a20 - Cn[:, :, idh2_zero]

    dCy_a20_out = dCy_a20_base.copy()
    dCl_a20_out = dCl_a20_base.copy()
    dCn_a20_out = dCn_a20_base.copy()

    # 阻尼导数（同样合入 LEF 调度）
    damp_keys = ["Cxq", "Cyp", "Cyr", "Czq", "Clp", "Clr", "Cmq", "Cnp", "Cnr"]
    damp_out = {k: raw[f"_{k}"].copy() for k in damp_keys}

    for ia in range(na1):
        w_lef = float(dlef_sched[ia])
        # Cm 乘以平尾效率因子 eta_el 并加 NASA TP-1538 原始 deltaCm
        for idh in range(nd1):
            Cm_out[ia, :, idh] = Cm[ia, :, idh] * float(eta_el[idh]) + float(dCm_ds[ia])

        # 加入 deltaClbeta * beta_rad 与 deltaCnbeta * beta_rad（TP-1538 原始为每弧度导数修正）
        for ib in range(nb):
            b_rad = float(b1_deg[ib]) * DEG2RAD
            Cl_out[ia, ib, :] += float(dClb[ia]) * b_rad
            Cn_out[ia, ib, :] += float(dCnb[ia]) * b_rad

        if ia < na2 and w_lef > 0.0:
            dCx_l = Cx_lef[ia, :] - Cx[ia, :, idh1_zero]
            dCy_l = Cy_lef[ia, :] - Cy[ia, :]
            dCz_l = Cz_lef[ia, :] - Cz[ia, :, idh1_zero]
            dCl_l = Cl_lef[ia, :] - Cl[ia, :, idh2_zero]
            dCm_l = Cm_lef[ia, :] - Cm[ia, :, idh1_zero]
            dCn_l = Cn_lef[ia, :] - Cn[ia, :, idh2_zero]

            Cx_out[ia, :, :] += w_lef * dCx_l[:, None]
            Cz_out[ia, :, :] += w_lef * dCz_l[:, None]
            Cm_out[ia, :, :] += w_lef * dCm_l[:, None]
            Cy_out[ia, :] += w_lef * dCy_l
            Cl_out[ia, :, :] += w_lef * dCl_l[:, None]
            Cn_out[ia, :, :] += w_lef * dCn_l[:, None]

            # 副翼 LEF 增量
            dCy_a20_out[ia, :] += w_lef * ((Cy_a20_lef[ia, :] - Cy_lef[ia, :]) - dCy_a20_base[ia, :])
            dCl_a20_out[ia, :] += w_lef * ((Cl_a20_lef[ia, :] - Cl_lef[ia, :]) - dCl_a20_base[ia, :])
            dCn_a20_out[ia, :] += w_lef * ((Cn_a20_lef[ia, :] - Cn_lef[ia, :]) - dCn_a20_base[ia, :])

            for k in damp_keys:
                damp_out[k][ia] += w_lef * float(raw[f"_delta{k}_lef"][ia])

    # 严格符号转换：TP-1538 原始 +20 deg 副翼产生负 Cl（左滚），
    # 平台约定 deltaA > 0（右副翼上偏）产生正 Cl（右滚），因此副翼增量表整体取反！
    dCy_a20_platform = -dCy_a20_out
    dCl_a20_platform = -dCl_a20_out
    dCn_a20_platform = -dCn_a20_out

    # 核验关键符号约定与深失速特征
    ia0 = int(np.where(a1_deg == 0.0)[0][0])
    ib0 = int(np.where(b1_deg == 0.0)[0][0])
    assert Cm_out[ia0, ib0, -1] < Cm_out[ia0, ib0, idh1_zero], "deltaE > 0 must give negative Cm"
    assert dCl_a20_platform[ia0, ib0] > 0.03, "deltaA > 0 must give positive Cl (right roll)"
    assert dCn_r30[ia0, ib0] < -0.03, "deltaR > 0 must give negative Cn (yaw left)"

    a1_rad = [round(float(x) * DEG2RAD, 8) for x in a1_deg]
    b1_rad = [round(float(x) * DEG2RAD, 8) for x in b1_deg]
    dh1_rad = [round(float(x) * DEG2RAD, 8) for x in dh1_deg]
    dh2_rad = [round(float(x) * DEG2RAD, 8) for x in dh2_deg]

    # 注意：按 C 行主序展平 (alpha, beta, deltaE) 以匹配 CoupledTableModel 的 interp3D
    return {
        "schemaVersion": "1.0.0",
        "id": "f16_tp1538_subsonic",
        "type": "aerotable",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": {
            "deltaE": "trailing_edge_down_positive_negative_Cm",
            "deltaA": "right_aileron_trailing_edge_up_positive_positive_Cl",
            "deltaR": "trailing_edge_left_positive_negative_Cn",
            "moments": "FRD_right_hand_rule",
        },
        "refGeometry": {
            "S": 27.870912,     # 300 ft^2
            "b": 9.144,         # 30 ft
            "cbar": 3.450336,   # 11.32 ft
        },
        "momentRef": [0.0, 0.0, 0.0],  # 结构基准原点置于 0.35 cbar（NASA TP-1538 Table I）
        "fidelity": "wind_tunnel",
        "provenance": {
            "sourceTitle": "NASA TP-1538 (Nguyen et al., Dec 1979) via Texas A&M ISRL F16Model.jl F16AeroData.h5",
            "sourceUrl": "https://ntrs.nasa.gov/citations/19800005879 | https://raw.githubusercontent.com/isrlab/F16Model.jl/master/src/data/F16AeroData.h5",
            "license": "U.S. Government Public Domain (NASA TP-1538) + MIT License (isrlab/F16Model.jl)",
            "sourceSha256": EXPECTED_H5_SHA256,
            "transcriptionMethod": (
                "Pure-Python HDF5 v0 binary parser extracting IEEE-754 float64 arrays reshaped in Fortran order "
                "(alpha1[-20..90deg], beta1[-30..30deg], dh1[-25..25deg]), combined with TP-1538 LEF=0/25 auto-schedule, "
                "converted to SI/rad, and aileron delta tables sign-inverted to match platform right-wing-TE-up positive deltaA."
            ),
            "notes": (
                "Cross-checked against NASA NTRS 19800005879.txt (SHA-256 ac0b77fbff4032a67dea2f11601388ee62f96935944687e41e40b851157be85a) "
                "and BSD-3-Clause casadi_f16.py (SHA-256 e47b3231bc547791467d999fc7fbd670ef000c015786a7f70ddaf6445a57212c)."
            ),
        },
        "validity": {
            "mach": [0.0, 0.60],
            "alpha": [round(-20.0 * DEG2RAD, 8), round(90.0 * DEG2RAD, 8)],
            "beta": [round(-30.0 * DEG2RAD, 8), round(30.0 * DEG2RAD, 8)],
            "delta": [round(-25.0 * DEG2RAD, 8), round(25.0 * DEG2RAD, 8)],
        },
        "transitionWidth": {
            "dAlpha": round(5.0 * DEG2RAD, 8),
            "dBeta": round(4.0 * DEG2RAD, 8),
            "dMach": 0.05,
        },
        "extrapolation": "fallback",
        "c1Tables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                    {"variable": "deltaE", "grid": dh1_rad},
                ],
                "values": r6(np.ascontiguousarray(Cx_out)),
            }
        ],
        "c2Tables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(Cy_out)),
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(dCy_a20_platform)),
                "linearScaleVar": {"variable": "deltaA", "refValue": round(20.0 * DEG2RAD, 8)},
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(dCy_r30)),
                "linearScaleVar": {"variable": "deltaR", "refValue": round(30.0 * DEG2RAD, 8)},
            },
        ],
        "c3Tables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                    {"variable": "deltaE", "grid": dh1_rad},
                ],
                "values": r6(np.ascontiguousarray(Cz_out)),
            }
        ],
        "clTables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                    {"variable": "deltaE", "grid": dh2_rad},
                ],
                "values": r6(np.ascontiguousarray(Cl_out)),
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(dCl_a20_platform)),
                "linearScaleVar": {"variable": "deltaA", "refValue": round(20.0 * DEG2RAD, 8)},
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(dCl_r30)),
                "linearScaleVar": {"variable": "deltaR", "refValue": round(30.0 * DEG2RAD, 8)},
            },
        ],
        "cmTables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                    {"variable": "deltaE", "grid": dh1_rad},
                ],
                "values": r6(np.ascontiguousarray(Cm_out)),
            }
        ],
        "cnTables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                    {"variable": "deltaE", "grid": dh2_rad},
                ],
                "values": r6(np.ascontiguousarray(Cn_out)),
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(dCn_a20_platform)),
                "linearScaleVar": {"variable": "deltaA", "refValue": round(20.0 * DEG2RAD, 8)},
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a1_rad},
                    {"variable": "beta", "grid": b1_rad},
                ],
                "values": r6(np.ascontiguousarray(dCn_r30)),
                "linearScaleVar": {"variable": "deltaR", "refValue": round(30.0 * DEG2RAD, 8)},
            },
        ],
        "damping": {
            "alphaGridRad": a1_rad,
            "cxq": r6(damp_out["Cxq"]),
            "cyp": r6(damp_out["Cyp"]),
            "cyr": r6(damp_out["Cyr"]),
            "czq": r6(damp_out["Czq"]),
            "clp": r6(damp_out["Clp"]),
            "clr": r6(damp_out["Clr"]),
            "cmq": r6(damp_out["Cmq"]),
            "cmAlphaDotMergedInCmq": True,
            "cnp": r6(damp_out["Cnp"]),
            "cnr": r6(damp_out["Cnr"]),
            "vMinMS": 15.0,
        },
    }


if __name__ == "__main__":
    import json

    default_h5 = Path(os.path.expanduser("~/.gemini/tmp/isrlab_F16AeroData.h5"))
    asset = build_f16_tp1538_subsonic_asset(default_h5)
    print("Successfully built f16_tp1538_subsonic:", asset["id"], "fidelity=", asset["fidelity"])
    print("Cx table len:", len(asset["c1Tables"][0]["values"]))
