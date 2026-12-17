#!/usr/bin/env python3
"""
AeroVec-6DOF 可复现资产生成主脚本（确定性，零随机数）。

生成全部 14 个模块化 JSON 资产与出处校验清单 assets/PROVENANCE_MANIFEST.json：
- assets/aerotables/
  1. f16_tp1538_subsonic.json        (wind_tunnel: NASA TP-1538 完整 [-20°, 90°])
  2. f16_synthetic_supersonic.json   (synthetic_extension: DATCOM/三维超声速扩展 M=0.55..2.0)
  3. fa18_harv_nasa.json             (illustrative: 方案 A，原 MDC 风洞表未公开，结合 NASA TM-107601 构型参数生成)
  4. su35_illustrative.json          (illustrative: 双发外倾 32° 矢量示范战机)
- assets/engines/
  1. f110_aven_parametric.json       (parametric_open: F110-GE-129 分表 + 轴对称 AVEN 喷口)
  2. f404_harv_vanes.json            (parametric_open: NASA TM-107601 F404-GE-400 + HARV 三轴偏流片)
  3. al41f1s_canted.json             (illustrative: 大推力加力涡扇 + 单平面外倾矢量喷口)
  4. sr_tvc_motor.json               (illustrative: 近距高敏捷固体火箭 + 4 片十字燃气舵)
  5. mr_glide_motor.json             (illustrative: 中距双推力固体火箭 + 高空背压出口面积 Ae)
- assets/airframes/
  1. f16_baseline.json
  2. fa18_harv_tvc.json
  3. su35_illustrative.json
- assets/vehicles/
  1. generic_sr_tvc_vehicle.json     (illustrative: 通用教学示意验证弹，不对标现实武器)
  2. generic_mr_glide_vehicle.json   (illustrative: 通用教学示意验证弹，不对标现实武器)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from parse_tp1538 import build_f16_tp1538_subsonic_asset, sha256_file

DEG2RAD = math.pi / 180.0
SIGN_CONVENTIONS = {
    "deltaE": "trailing_edge_down_positive_negative_Cm",
    "deltaA": "right_aileron_trailing_edge_up_positive_positive_Cl",
    "deltaR": "trailing_edge_left_positive_negative_Cn",
    "moments": "FRD_right_hand_rule",
}


def smoothstep01(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def r6(v: float) -> float:
    rv = round(float(v), 6)
    return 0.0 if rv == 0.0 else rv


def r8(v: float) -> float:
    rv = round(float(v), 8)
    return 0.0 if rv == 0.0 else rv


def wing_lift_slope_3d(mach: float, ar: float, half_chord_sweep_rad: float) -> float:
    """与 packages/core/src/aero/AnalyticalSupersonic.ts 同源的三维有限展弦比升力线斜率。"""
    tan_sw = math.tan(half_chord_sweep_rad)

    def sub_slope(m: float) -> float:
        b2 = max(1.0 - m * m, 1e-4)
        return (2.0 * math.pi * ar) / (2.0 + math.sqrt(4.0 + ar * ar * b2 * (1.0 + tan_sw * tan_sw / b2)))

    def sup_slope(m: float) -> float:
        beta = math.sqrt(max(m * m - 1.0, 1e-4))
        tip = max(0.25, 1.0 - 1.0 / (2.0 * ar * beta))
        sw = 1.0 / math.sqrt(1.0 + 0.35 * tan_sw * tan_sw)
        return (4.0 / beta) * tip * sw

    if mach <= 0.85:
        return sub_slope(mach)
    if mach >= 1.20:
        return sup_slope(mach)
    u = smoothstep01((mach - 0.85) / 0.35)
    c_sub = sub_slope(0.85)
    c_sup = sup_slope(1.20)
    return c_sub * (1.0 - u) + c_sup * u + 0.08 * math.sin(math.pi * u) * min(c_sub, c_sup)


def wing_cd0_3d(mach: float, cd0_sub: float, wave_peak: float) -> float:
    if mach <= 0.78:
        return cd0_sub
    if mach <= 1.05:
        return cd0_sub + wave_peak * smoothstep01((mach - 0.78) / 0.27)
    decay = 1.0 / math.pow(mach / 1.05, 0.55)
    return cd0_sub + wave_peak * (0.45 + 0.55 * decay)


def ac_shift_ratio(mach: float) -> float:
    if mach <= 0.85:
        return 0.0
    if mach >= 1.25:
        return 0.20
    return 0.20 * smoothstep01((mach - 0.85) / 0.40)


def generate_parametric_fighter_aerotable(
    *,
    asset_id: str,
    fidelity: str,
    provenance: dict[str, str],
    ref_geom: dict[str, float],
    moment_ref: list[float],
    alpha_deg: list[float],
    beta_deg: list[float],
    mach_grid: list[float],
    de_deg: list[float],
    validity_mach: list[float],
    transition_width: dict[str, float],
    ar: float,
    sweep_deg: float,
    cd0_sub: float,
    wave_peak: float,
    oswald_e: float,
    alpha_stall_deg: float,
    cl_max_peak: float,
    cm0_sub: float,
    static_margin_sub: float,
    cm_de_sub: float,
    cz_de_sub: float,
    cy_beta_sub: float,
    cl_beta_sub: float,
    cn_beta_sub: float,
    cl_da_sub: float,
    cn_da_sub: float,
    cy_dr_sub: float,
    cn_dr_sub: float,
    cl_dr_sub: float,
    cmq_base: float,
    clp_base: float,
    cnr_base: float,
    high_alpha_cn_fade_deg: float = 38.0,
) -> dict[str, Any]:
    """
    生成物理自洽的 4D/3D 耦合 FRD 体轴气动表（覆盖亚/跨/超声速及大迎角失速与过失速区），
    严格遵循平台统一 signConventions 与 FRD 右手定则。
    """
    sweep_rad = sweep_deg * DEG2RAD
    a_rad = [r8(x * DEG2RAD) for x in alpha_deg]
    b_rad = [r8(x * DEG2RAD) for x in beta_deg]
    de_rad = [r8(x * DEG2RAD) for x in de_deg]

    na, nb, nm, nde = len(alpha_deg), len(beta_deg), len(mach_grid), len(de_deg)
    cx_vals = np.zeros((na, nb, nm, nde))
    cz_vals = np.zeros((na, nb, nm, nde))
    cm_vals = np.zeros((na, nb, nm, nde))
    cy_vals = np.zeros((na, nb, nm))
    cl_vals = np.zeros((na, nb, nm))
    cn_vals = np.zeros((na, nb, nm))

    dcy_da = np.zeros((na, nm))
    dcl_da = np.zeros((na, nm))
    dcn_da = np.zeros((na, nm))
    dcy_dr = np.zeros((na, nm))
    dcl_dr = np.zeros((na, nm))
    dcn_dr = np.zeros((na, nm))

    for im, m in enumerate(mach_grid):
        cla = wing_lift_slope_3d(m, ar, sweep_rad)
        cd0 = wing_cd0_3d(m, cd0_sub, wave_peak)
        dac = ac_shift_ratio(m)
        # 超声速操纵面效率因波系与激波略降
        ctrl_m_scale = 1.0 if m <= 0.9 else max(0.52, 1.0 - 0.35 * min(1.0, (m - 0.9) / 1.1))
        # 亚/跨/超声速有效静裕度（超声速气动中心后移使 Cm_alpha 更负）
        sm_eff = static_margin_sub + dac

        for ia, ad in enumerate(alpha_deg):
            arad = ad * DEG2RAD
            ca, sa = math.cos(arad), math.sin(arad)
            abs_a = abs(ad)

            # 附着流权重（柔和失速过渡，支持 LERX 涡升力至 alpha_stall_deg）
            w_att = 1.0 - smoothstep01((abs_a - (alpha_stall_deg - 10.0)) / 22.0)
            # 附着升力 + LERX 涡升力 + 失速后平板法向力平滑融合
            cl_lin = cla * math.sin(arad) * math.cos(arad)
            # 温和限制线性升力峰值
            cl_att = cl_max_peak * math.tanh(cl_lin / max(cl_max_peak, 0.5))
            cl_post = 1.15 * math.sin(2.0 * arad)
            cl_clean = w_att * cl_att + (1.0 - w_att) * cl_post

            # 阻力：零升波阻 + 附着诱导阻力 + 失速后分离压差阻力
            k_ind = 1.0 / (math.pi * oswald_e * ar)
            cd_att = cd0 + k_ind * cl_clean * cl_clean
            cd_post = cd0 + 1.75 * (sa * sa)
            cd_clean = w_att * cd_att + (1.0 - w_att) * cd_post

            # 舵效随大迎角分离衰减（保留过失速残余操纵效）
            a_ctrl_fade = 1.0 - 0.62 * smoothstep01((abs_a - 28.0) / 38.0)
            r_ctrl_fade = 1.0 - 0.78 * smoothstep01((abs_a - 25.0) / 35.0)
            e_ctrl_fade = 1.0 - 0.50 * smoothstep01((abs_a - 35.0) / 45.0)

            dcy_da[ia, im] = 0.0
            dcl_da[ia, im] = cl_da_sub * ctrl_m_scale * a_ctrl_fade * (20.0 * DEG2RAD)
            # 大迎角副翼出现逆偏航特征
            adverse_yaw_factor = 1.0 + 1.8 * smoothstep01((abs_a - 15.0) / 25.0)
            dcn_da[ia, im] = cn_da_sub * adverse_yaw_factor * ctrl_m_scale * a_ctrl_fade * (20.0 * DEG2RAD)

            dcy_dr[ia, im] = cy_dr_sub * ctrl_m_scale * r_ctrl_fade * (30.0 * DEG2RAD)
            dcl_dr[ia, im] = cl_dr_sub * ctrl_m_scale * r_ctrl_fade * (30.0 * DEG2RAD)
            dcn_dr[ia, im] = cn_dr_sub * ctrl_m_scale * r_ctrl_fade * (30.0 * DEG2RAD)

            # 航向静稳定性在大迎角因机身遮挡垂尾显著衰减，但保持温和物理有界
            cn_beta_eff = cn_beta_sub * (1.0 - 0.85 * smoothstep01((abs_a - high_alpha_cn_fade_deg) / 25.0))
            cl_beta_eff = cl_beta_sub * (1.0 + 0.55 * smoothstep01((abs_a - 10.0) / 25.0))

            for ib, bd in enumerate(beta_deg):
                brad = bd * DEG2RAD
                cb = math.cos(brad)
                sb = math.sin(brad)

                cy_vals[ia, ib, im] = cy_beta_sub * sb * cb - 0.25 * sb * abs(sb)
                cl_vals[ia, ib, im] = cl_beta_eff * sb * cb
                cn_vals[ia, ib, im] = cn_beta_eff * sb * cb

                # 侧滑引起的升力略降与阻力略增
                beta_drag = 0.35 * sb * sb
                beta_lift_scale = cb * cb

                for ide, ded in enumerate(de_deg):
                    derad = ded * DEG2RAD
                    cl_tot = cl_clean * beta_lift_scale - cz_de_sub * ctrl_m_scale * e_ctrl_fade * derad * ca
                    cd_tot = cd_clean + beta_drag + 0.08 * (derad * derad)

                    # 稳定轴 [-CD, -CL] 转至 FRD 体轴 [CX, CZ]
                    cx_b = -cd_tot * ca + cl_tot * sa
                    cz_b = -cd_tot * sa - cl_tot * ca

                    # 俯仰力矩：静稳定恢复 + 平尾操控（deltaE > 0 -> Cm < 0）+ 大迎角低头恢复
                    cm_alpha_term = -sm_eff * cl_clean
                    cm_high_a_nose_down = -0.18 * smoothstep01((abs_a - 50.0) / 35.0) * (1.0 if ad >= 0 else -1.0)
                    cm_de_term = cm_de_sub * ctrl_m_scale * e_ctrl_fade * derad
                    cm_b = cm0_sub * (1.0 - 0.5 * dac) + cm_alpha_term + cm_high_a_nose_down + cm_de_term

                    cx_vals[ia, ib, im, ide] = cx_b
                    cz_vals[ia, ib, im, ide] = cz_b
                    cm_vals[ia, ib, im, ide] = cm_b

    # 旋转阻尼随迎角变化（失速区滚转/偏航阻尼适度衰减，但过失速保持物理阻尼不发散）
    clp_arr = []
    cmq_arr = []
    cnr_arr = []
    clr_arr = []
    cnp_arr = []
    cyp_arr = []
    cyr_arr = []
    czq_arr = []
    cxq_arr = []
    for ad in alpha_deg:
        abs_a = abs(ad)
        w_st = smoothstep01((abs_a - 25.0) / 30.0)
        clp_arr.append(r6(clp_base * (1.0 - 0.45 * w_st)))
        cmq_arr.append(r6(cmq_base * (1.0 - 0.30 * w_st)))
        cnr_arr.append(r6(cnr_base * (1.0 - 0.40 * w_st)))
        clr_arr.append(r6(0.12 + 0.10 * math.sin(ad * DEG2RAD)))
        cnp_arr.append(r6(-0.04 - 0.06 * math.sin(ad * DEG2RAD)))
        cyp_arr.append(r6(-0.05 * math.sin(ad * DEG2RAD)))
        cyr_arr.append(r6(0.28 * (1.0 - 0.5 * w_st)))
        czq_arr.append(r6(-4.5 * (1.0 - 0.4 * w_st)))
        cxq_arr.append(r6(-0.25 * math.sin(ad * DEG2RAD)))

    return {
        "schemaVersion": "1.0.0",
        "id": asset_id,
        "type": "aerotable",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": SIGN_CONVENTIONS,
        "refGeometry": ref_geom,
        "momentRef": moment_ref,
        "fidelity": fidelity,
        "provenance": provenance,
        "validity": {
            "mach": validity_mach,
            "alpha": [a_rad[0], a_rad[-1]],
            "beta": [b_rad[0], b_rad[-1]],
            "delta": [de_rad[0], de_rad[-1]],
        },
        "transitionWidth": transition_width,
        "extrapolation": "fallback",
        "c1Tables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "beta", "grid": b_rad},
                    {"variable": "mach", "grid": mach_grid},
                    {"variable": "deltaE", "grid": de_rad},
                ],
                "values": [r6(v) for v in cx_vals.ravel()],
            }
        ],
        "c2Tables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "beta", "grid": b_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in cy_vals.ravel()],
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in dcy_da.ravel()],
                "linearScaleVar": {"variable": "deltaA", "refValue": r8(20.0 * DEG2RAD)},
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in dcy_dr.ravel()],
                "linearScaleVar": {"variable": "deltaR", "refValue": r8(30.0 * DEG2RAD)},
            },
        ],
        "c3Tables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "beta", "grid": b_rad},
                    {"variable": "mach", "grid": mach_grid},
                    {"variable": "deltaE", "grid": de_rad},
                ],
                "values": [r6(v) for v in cz_vals.ravel()],
            }
        ],
        "clTables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "beta", "grid": b_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in cl_vals.ravel()],
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in dcl_da.ravel()],
                "linearScaleVar": {"variable": "deltaA", "refValue": r8(20.0 * DEG2RAD)},
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in dcl_dr.ravel()],
                "linearScaleVar": {"variable": "deltaR", "refValue": r8(30.0 * DEG2RAD)},
            },
        ],
        "cmTables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "beta", "grid": b_rad},
                    {"variable": "mach", "grid": mach_grid},
                    {"variable": "deltaE", "grid": de_rad},
                ],
                "values": [r6(v) for v in cm_vals.ravel()],
            }
        ],
        "cnTables": [
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "beta", "grid": b_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in cn_vals.ravel()],
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in dcn_da.ravel()],
                "linearScaleVar": {"variable": "deltaA", "refValue": r8(20.0 * DEG2RAD)},
            },
            {
                "axes": [
                    {"variable": "alpha", "grid": a_rad},
                    {"variable": "mach", "grid": mach_grid},
                ],
                "values": [r6(v) for v in dcn_dr.ravel()],
                "linearScaleVar": {"variable": "deltaR", "refValue": r8(30.0 * DEG2RAD)},
            },
        ],
        "damping": {
            "alphaGridRad": a_rad,
            "cxq": cxq_arr,
            "cyp": cyp_arr,
            "cyr": cyr_arr,
            "czq": czq_arr,
            "clp": clp_arr,
            "clr": clr_arr,
            "cmq": cmq_arr,
            "cmAlphaDotMergedInCmq": True,
            "cnp": cnp_arr,
            "cnr": cnr_arr,
            "vMinMS": 15.0,
        },
    }


def isa_density_ratio(alt_m: float) -> float:
    """ISA 1976 近似密度比，用于参数化涡扇高度特性生成。"""
    if alt_m <= 11000.0:
        return math.pow(1.0 - 0.0065 * alt_m / 288.15, 4.25588)
    return 0.297076 * math.exp(-(alt_m - 11000.0) / 6341.62)


def generate_turbofan_engine(
    *,
    engine_id: str,
    fidelity: str,
    provenance: dict[str, str],
    sl_mil_net_n: float,
    sl_ab_net_n: float,
    sl_idle_n: float,
    sl_mdot_mil_kgs: float,
    sfc_mil_kg_ns: float,
    ab_extra_fuel_kgs: float,
    inlet_point: list[float],
    hinge_point: list[float],
    rotor_inertia: float,
    rotor_max_rpm: float,
    nozzle_axes: list[dict[str, Any]],
    cone_limit_rad: float | None,
    k_loss: float,
) -> dict[str, Any]:
    """生成 F_gross(M, h, PLA) 与 mdot_air(M, h, PLA) 严格分离的参数化涡扇资产。"""
    mach_grid = [0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0]
    alt_grid = [0.0, 3000.0, 6000.0, 10000.0, 14000.0, 18000.0]
    pla_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]  # 0=慢车, 1.0=最大军推(MIL), 1.25=全加力(MAX AB)

    f_gross_vals: list[float] = []
    mdot_vals: list[float] = []

    for m in mach_grid:
        a_sl = 340.294
        ram_recovery = 1.0 + 0.18 * m * m if m <= 1.2 else (1.0 + 0.18 * 1.44) * (1.0 - 0.08 * (m - 1.2))
        for h in alt_grid:
            sigma = isa_density_ratio(h)
            t_ratio = max(0.751865, 1.0 - 0.0065 * min(h, 11000.0) / 288.15)
            v_air = m * a_sl * math.sqrt(t_ratio)
            alt_scale = math.pow(sigma, 0.78)
            mdot_base = sl_mdot_mil_kgs * math.pow(sigma, 0.85) * (1.0 + 0.35 * m)

            for pla in pla_grid:
                if pla <= 1.0:
                    # 慢车至最大军推的非线性推力与流量曲线
                    spool_f = math.pow(pla, 1.35)
                    net_target = sl_idle_n * sigma + (sl_mil_net_n - sl_idle_n) * spool_f * alt_scale * ram_recovery
                    mdot = mdot_base * (0.28 + 0.72 * math.pow(pla, 0.85))
                else:
                    ab_frac = (pla - 1.0) / 0.25
                    # 加力主要增加排气温度与喷速（毛推力大增），核心进气量基本维持在最大军推附近
                    ab_mach_boost = 1.0 + 0.30 * m
                    mil_net = sl_mil_net_n * alt_scale * ram_recovery
                    ab_extra = (sl_ab_net_n - sl_mil_net_n) * ab_frac * alt_scale * ram_recovery * ab_mach_boost
                    net_target = mil_net + ab_extra
                    mdot = mdot_base * (1.0 + 0.03 * ab_frac)

                # 分离原则：F_gross = F_net + mdot_air * V_air（使水平飞行 F_gross - F_ram 还原真实净推力）
                f_gross = max(sl_idle_n * sigma, net_target + mdot * v_air)
                f_gross_vals.append(r6(f_gross))
                mdot_vals.append(r6(mdot))

    eng: dict[str, Any] = {
        "schemaVersion": "1.0.0",
        "id": engine_id,
        "type": "engine",
        "kind": "turbofan",
        "units": "SI",
        "fidelity": fidelity,
        "provenance": provenance,
        "F_gross": {
            "machGrid": mach_grid,
            "altitudeGridM": alt_grid,
            "plaGrid": pla_grid,
            "values": f_gross_vals,
        },
        "mdot_air": {
            "machGrid": mach_grid,
            "altitudeGridM": alt_grid,
            "plaGrid": pla_grid,
            "values": mdot_vals,
        },
        "idleThrust": sl_idle_n,
        "plaMap": {
            "throttleGrid": [0.0, 0.77, 0.80, 1.0],
            "plaValues": [0.0, 1.0, 1.05, 1.25],
        },
        "sfcTable": sfc_mil_kg_ns,
        "afterburner": {
            "milMaxPla": 1.0,
            "ignitePla": 1.03,
            "extinguishPla": 0.99,
            "ignitionDelaySec": 0.25,
            "minSpoolForIgnition": 0.85,
            "afterburnerFuelFlow": ab_extra_fuel_kgs,
        },
        "inletPoint": inlet_point,
        "inletDistortion": {
            "alphaStartRad": r8(35.0 * DEG2RAD),
            "alphaFullRad": r8(75.0 * DEG2RAD),
            "maxThrustLossFraction": 0.20,
            "maxMassFlowLossFraction": 0.18,
        },
        "spool": {
            "tauAccelIdleSec": 2.1,
            "tauAccelHighSec": 0.65,
            "tauDecelSec": 0.95,
            "maxRatePerSec": 1.8,
        },
        "rotor": {
            "inertia": rotor_inertia,
            "maxRpm": rotor_max_rpm,
            "idleRpmRatio": 0.58,
            "axis": [1.0, 0.0, 0.0],
            "spinDir": 1,
        },
        "hingePoint": hinge_point,
        "thrustLineAngles": {"pitchRad": 0.0, "yawRad": 0.0},
        "nozzleAxes": nozzle_axes,
        "kLoss": k_loss,
    }
    if cone_limit_rad is not None:
        eng["coneLimitRad"] = r8(cone_limit_rad)
    return eng


def make_tricycle_gear(
    mass_kg: float,
    nose_x: float,
    main_x: float,
    main_y: float,
    attach_z: float,
    strut_len: float,
    max_ground_speed: float = 115.0,
) -> dict[str, Any]:
    """按整机质量比例生成满足 V_max * dt_sub / L < 2 刚性门禁的三点式油气起落架。"""
    scale = mass_kg / 9300.0
    return {
        "baseStepDtSec": 0.005,
        "substepsOnContact": 4,
        "groundNedZM": 0.0,
        "maxGroundSpeedMs": max_ground_speed,
        "contactPredictMarginM": 0.01,
        "struts": [
            {
                "id": "nose",
                "attachPointM": [nose_x, 0.0, attach_z],
                "strutAxisBody": [0.0, 0.0, 1.0],
                "uncompressedLengthM": strut_len,
                "maxStrokeM": 0.45,
                "preloadN": r6(3000.0 * scale),
                "springStiffnessNPerM": r6(8.5e4 * scale),
                "springQuadraticNPerM2": r6(6.0e4 * scale),
                "gasCompressionRatio": 0.45,
                "gasPolytropicIndex": 1.2,
                "gasReferenceForceN": r6(4500.0 * scale),
                "compressionDampingNsPerM": r6(2.4e4 * scale),
                "compressionQuadraticDampingNs2PerM2": r6(6.0e3 * scale),
                "reboundDampingNsPerM": r6(5.5e4 * scale),
                "reboundQuadraticDampingNs2PerM2": r6(1.0e4 * scale),
                "steerable": True,
                "maxSteerAngleRad": r8(32.0 * DEG2RAD),
                "brakeGroup": "none",
                "tire": {
                    "relaxationLengthLongM": 0.45,
                    "relaxationLengthLatM": 0.45,
                    "rollingFrictionCoeff": 0.02,
                    "brakeFrictionCoeff": 0.65,
                    "lateralFrictionCoeff": 0.85,
                    "corneringStiffnessPerLoad": 7.5,
                    "bristleStiffnessNPerM": r6(2.5e5 * scale),
                    "bristleDampingNsPerM": r6(3.5e4 * scale),
                    "lowSpeedTransitionMs": 0.04,
                    "bristleEngageSpeedMs": 0.015,
                    "airborneDecayTauSec": 0.05,
                },
            },
            {
                "id": "main_left",
                "attachPointM": [main_x, -main_y, attach_z],
                "strutAxisBody": [0.0, 0.0, 1.0],
                "uncompressedLengthM": strut_len,
                "maxStrokeM": 0.40,
                "preloadN": r6(8000.0 * scale),
                "springStiffnessNPerM": r6(2.2e5 * scale),
                "springQuadraticNPerM2": r6(1.8e5 * scale),
                "gasCompressionRatio": 0.45,
                "gasPolytropicIndex": 1.2,
                "gasReferenceForceN": r6(1.2e4 * scale),
                "compressionDampingNsPerM": r6(5.8e4 * scale),
                "compressionQuadraticDampingNs2PerM2": r6(1.8e4 * scale),
                "reboundDampingNsPerM": r6(1.35e5 * scale),
                "reboundQuadraticDampingNs2PerM2": r6(2.5e4 * scale),
                "steerable": False,
                "maxSteerAngleRad": 0.0,
                "brakeGroup": "left",
                "tire": {
                    "relaxationLengthLongM": 0.50,
                    "relaxationLengthLatM": 0.50,
                    "rollingFrictionCoeff": 0.02,
                    "brakeFrictionCoeff": 0.72,
                    "lateralFrictionCoeff": 0.90,
                    "corneringStiffnessPerLoad": 8.0,
                    "bristleStiffnessNPerM": r6(4.5e5 * scale),
                    "bristleDampingNsPerM": r6(6.0e4 * scale),
                    "lowSpeedTransitionMs": 0.04,
                    "bristleEngageSpeedMs": 0.015,
                    "airborneDecayTauSec": 0.05,
                },
            },
            {
                "id": "main_right",
                "attachPointM": [main_x, main_y, attach_z],
                "strutAxisBody": [0.0, 0.0, 1.0],
                "uncompressedLengthM": strut_len,
                "maxStrokeM": 0.40,
                "preloadN": r6(8000.0 * scale),
                "springStiffnessNPerM": r6(2.2e5 * scale),
                "springQuadraticNPerM2": r6(1.8e5 * scale),
                "gasCompressionRatio": 0.45,
                "gasPolytropicIndex": 1.2,
                "gasReferenceForceN": r6(1.2e4 * scale),
                "compressionDampingNsPerM": r6(5.8e4 * scale),
                "compressionQuadraticDampingNs2PerM2": r6(1.8e4 * scale),
                "reboundDampingNsPerM": r6(1.35e5 * scale),
                "reboundQuadraticDampingNs2PerM2": r6(2.5e4 * scale),
                "steerable": False,
                "maxSteerAngleRad": 0.0,
                "brakeGroup": "right",
                "tire": {
                    "relaxationLengthLongM": 0.50,
                    "relaxationLengthLatM": 0.50,
                    "rollingFrictionCoeff": 0.02,
                    "brakeFrictionCoeff": 0.72,
                    "lateralFrictionCoeff": 0.90,
                    "corneringStiffnessPerLoad": 8.0,
                    "bristleStiffnessNPerM": r6(4.5e5 * scale),
                    "bristleDampingNsPerM": r6(6.0e4 * scale),
                    "lowSpeedTransitionMs": 0.04,
                    "bristleEngageSpeedMs": 0.015,
                    "airborneDecayTauSec": 0.05,
                },
            },
        ],
    }


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assets_dir = repo_root / "assets"
    h5_path = Path(os.path.expanduser("~/.gemini/tmp/isrlab_F16AeroData.h5"))

    manifest_entries: list[dict[str, Any]] = []

    def emit(rel_path: str, data: dict[str, Any]) -> None:
        out_path = assets_dir / rel_path
        digest = write_json(out_path, data)
        manifest_entries.append(
            {
                "path": f"assets/{rel_path}",
                "id": data["id"],
                "type": data["type"],
                "fidelity": data["fidelity"],
                "sha256": digest,
                "provenance": data["provenance"],
            }
        )

    # =========================================================================
    # 1. 气动数据表资产 (assets/aerotables/)
    # =========================================================================

    # 1a. f16_tp1538_subsonic (唯一 wind_tunnel 真实风洞表)
    f16_sub = build_f16_tp1538_subsonic_asset(h5_path)
    emit("aerotables/f16_tp1538_subsonic.json", f16_sub)

    # 1b. f16_synthetic_supersonic (synthetic_extension, M=0.55..2.0)
    f16_sup = generate_parametric_fighter_aerotable(
        asset_id="f16_synthetic_supersonic",
        fidelity="synthetic_extension",
        provenance={
            "sourceTitle": "AeroVec-6DOF Reproducible DATCOM/3D Supersonic Extension Script (generate_all.py)",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT / Independently authored from textbook 3D Helmbold & supersonic lift-line formulas",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Deterministic analytical 3D Helmbold/transonic wave-drag/supersonic tip-corrected wing + tail model anchored to F-16 geometry (S=27.87 m^2, b=9.144 m, AR=3.0).",
            "notes": "Explicitly tagged synthetic_extension; telemetry UI must display '合成数据' badge when Mach > 0.55.",
        },
        ref_geom={"S": 27.870912, "b": 9.144, "cbar": 3.450336},
        moment_ref=[0.0, 0.0, 0.0],
        alpha_deg=[-20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0],
        beta_deg=[-20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0],
        mach_grid=[0.55, 0.70, 0.85, 0.95, 1.05, 1.25, 1.60, 2.00],
        de_deg=[-25.0, -10.0, 0.0, 10.0, 25.0],
        validity_mach=[0.55, 2.00],
        transition_width={"dAlpha": r8(4.0 * DEG2RAD), "dBeta": r8(3.0 * DEG2RAD), "dMach": 0.08},
        ar=3.0,
        sweep_deg=32.0,
        cd0_sub=0.021,
        wave_peak=0.026,
        oswald_e=0.78,
        alpha_stall_deg=32.0,
        cl_max_peak=1.58,
        cm0_sub=-0.020,
        static_margin_sub=-0.015,  # F-16 0.35 cbar 亚声速放宽静稳定，跨/超声速随 dac=+0.20 转为强静稳定
        cm_de_sub=-0.62,
        cz_de_sub=-0.42,
        cy_beta_sub=-0.95,
        cl_beta_sub=-0.095,
        cn_beta_sub=0.22,
        cl_da_sub=0.145,
        cn_da_sub=-0.018,
        cy_dr_sub=0.19,
        cn_dr_sub=-0.088,
        cl_dr_sub=0.022,
        cmq_base=-6.2,
        clp_base=-0.42,
        cnr_base=-0.38,
    )
    emit("aerotables/f16_synthetic_supersonic.json", f16_sup)

    # 1c. fa18_harv_nasa (按用户批准方案 A：显式标 illustrative，原 MDC/NASA 风洞表未公开)
    fa18_aero = generate_parametric_fighter_aerotable(
        asset_id="fa18_harv_nasa",
        fidelity="illustrative",
        provenance={
            "sourceTitle": "NASA TM-107601 F/A-18 HARV Configuration + Illustrative High-Alpha Aerodynamic Table (Option A)",
            "sourceUrl": "https://ntrs.nasa.gov/api/citations/19920024293/downloads/19920024293.txt | scripts/gen-assets/generate_all.py",
            "license": "U.S. Government Public Domain (TM-107601 geometry/mass) + Project MIT (illustrative aero generation)",
            "sourceSha256": "9b656e78b7f19b3940cb243dae8be6fd3c626bd68d18b49d039e97440bfad230",
            "transcriptionMethod": (
                "Original McDonnell Douglas (MDC A7247 / mdcf18) F/A-18 wind-tunnel lookup files are proprietary and "
                "not included in public NASA TM-107601. Per approved Option A, airframe geometry/mass/inertia/TVCS limits "
                "are transcribed from NASA TM-107601, while this aerodynamic table is deterministically generated and "
                "explicitly labeled fidelity='illustrative' (never wind_tunnel)."
            ),
            "notes": "Used for high-alpha post-stall & spin recovery consistency demonstrations; telemetry UI displays illustrative/synthetic badge.",
        },
        ref_geom={"S": 37.161216, "b": 11.405616, "cbar": 3.511296},  # 400 ft^2, 37.42 ft, 11.52 ft
        moment_ref=[0.0, 0.0, 0.0],
        alpha_deg=[-15.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0],
        beta_deg=[-30.0, -15.0, -5.0, 0.0, 5.0, 15.0, 30.0],
        mach_grid=[0.0, 0.35, 0.70, 0.95, 1.25, 1.80],
        de_deg=[-24.0, -12.0, 0.0, 10.5],  # NASA TM-107601 真实平尾限位 [-24°, +10.5°]
        validity_mach=[0.0, 1.80],
        transition_width={"dAlpha": r8(5.0 * DEG2RAD), "dBeta": r8(4.0 * DEG2RAD), "dMach": 0.08},
        ar=3.5,
        sweep_deg=20.0,
        cd0_sub=0.024,
        wave_peak=0.030,
        oswald_e=0.80,
        alpha_stall_deg=38.0,  # 大边条 LERX 涡升力延缓失速至 ~38°
        cl_max_peak=1.78,
        cm0_sub=-0.018,
        static_margin_sub=0.045,
        cm_de_sub=-0.78,
        cz_de_sub=-0.52,
        cy_beta_sub=-1.05,
        cl_beta_sub=-0.11,
        cn_beta_sub=0.18,
        cl_da_sub=0.15,
        cn_da_sub=-0.022,
        cy_dr_sub=0.22,
        cn_dr_sub=-0.095,
        cl_dr_sub=0.025,
        cmq_base=-7.5,
        clp_base=-0.46,
        cnr_base=-0.40,
        high_alpha_cn_fade_deg=35.0,
    )
    emit("aerotables/fa18_harv_nasa.json", fa18_aero)

    # 1d. su35_illustrative (illustrative)
    su35_aero = generate_parametric_fighter_aerotable(
        asset_id="su35_illustrative",
        fidelity="illustrative",
        provenance={
            "sourceTitle": "Illustrative Twin-Engine Canted-32deg TVC Fighter Aerodynamic Table",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (illustrative aerodynamic demonstration model)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Deterministic illustrative twin-tail supermaneuverable fighter aerodynamic table covering alpha in [-15°, 90°], Mach in [0, 2.2].",
            "notes": "Explicitly illustrative for canted 32-deg dual-nozzle geometry and post-stall consistency demonstrations.",
        },
        ref_geom={"S": 62.0, "b": 14.7, "cbar": 4.65},
        moment_ref=[0.0, 0.0, 0.0],
        alpha_deg=[-15.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0],
        beta_deg=[-30.0, -15.0, -5.0, 0.0, 5.0, 15.0, 30.0],
        mach_grid=[0.0, 0.35, 0.75, 0.95, 1.25, 1.70, 2.20],
        de_deg=[-25.0, -10.0, 0.0, 10.0, 25.0],
        validity_mach=[0.0, 2.20],
        transition_width={"dAlpha": r8(5.0 * DEG2RAD), "dBeta": r8(4.0 * DEG2RAD), "dMach": 0.10},
        ar=3.48,
        sweep_deg=35.0,
        cd0_sub=0.022,
        wave_peak=0.028,
        oswald_e=0.80,
        alpha_stall_deg=36.0,
        cl_max_peak=1.72,
        cm0_sub=-0.015,
        static_margin_sub=-0.01,
        cm_de_sub=-0.82,
        cz_de_sub=-0.50,
        cy_beta_sub=-1.02,
        cl_beta_sub=-0.10,
        cn_beta_sub=0.19,
        cl_da_sub=0.145,
        cn_da_sub=-0.020,
        cy_dr_sub=0.24,
        cn_dr_sub=-0.105,
        cl_dr_sub=0.024,
        cmq_base=-7.0,
        clp_base=-0.45,
        cnr_base=-0.38,
        high_alpha_cn_fade_deg=36.0,
    )
    emit("aerotables/su35_illustrative.json", su35_aero)

    # =========================================================================
    # 2. 发动机资产 (assets/engines/)
    # =========================================================================

    # 2a. f110_aven_parametric
    f110 = generate_turbofan_engine(
        engine_id="f110_aven_parametric",
        fidelity="parametric_open",
        provenance={
            "sourceTitle": "Parametric Open-Envelope F110-GE-129 Afterburning Turbofan + Axisymmetric AVEN Nozzle",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (parametric synthesis from public sea-level MIL/AB thrust & airflow specs)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Separate F_gross(M,h,PLA) and mdot_air(M,h,PLA) 3D tables generated from public MIL (~76 kN), MAX AB (~129 kN), and SL airflow (~122 kg/s) ratings.",
        },
        sl_mil_net_n=76000.0,
        sl_ab_net_n=129000.0,
        sl_idle_n=4200.0,
        sl_mdot_mil_kgs=122.0,
        sfc_mil_kg_ns=2.05e-5,
        ab_extra_fuel_kgs=3.9,
        inlet_point=[2.40, 0.0, 0.65],
        hinge_point=[-4.85, 0.0, 0.0],
        rotor_inertia=12.5,
        rotor_max_rpm=12500.0,
        nozzle_axes=[
            {
                "name": "pitch",
                "axis": [0.0, 1.0, 0.0],
                "minRad": r8(-20.0 * DEG2RAD),
                "maxRad": r8(20.0 * DEG2RAD),
                "maxRateRadPerSec": r8(60.0 * DEG2RAD),
                "tauSec": 0.04,
            },
            {
                "name": "yaw",
                "axis": [0.0, 0.0, 1.0],
                "minRad": r8(-20.0 * DEG2RAD),
                "maxRad": r8(20.0 * DEG2RAD),
                "maxRateRadPerSec": r8(60.0 * DEG2RAD),
                "tauSec": 0.04,
            },
        ],
        cone_limit_rad=20.0 * DEG2RAD,
        k_loss=0.08,
    )
    emit("engines/f110_aven_parametric.json", f110)

    # 2b. f404_harv_vanes (NASA TM-107601 公开 F404-GE-400 + HARV 偏流片速率 80°/s)
    f404 = generate_turbofan_engine(
        engine_id="f404_harv_vanes",
        fidelity="parametric_open",
        provenance={
            "sourceTitle": "NASA TM-107601 & TM-4772 F404-GE-400 + HARV 3-Vane Thrust Vectoring System",
            "sourceUrl": "https://ntrs.nasa.gov/api/citations/19920024293/downloads/19920024293.txt",
            "license": "U.S. Government Public Domain (TM-107601/TM-4772 limits) + Project MIT (parametric 3D tables)",
            "sourceSha256": "9b656e78b7f19b3940cb243dae8be6fd3c626bd68d18b49d039e97440bfad230",
            "transcriptionMethod": "Single-engine F404-GE-400 separated F_gross/mdot_air tables paired with NASA HARV effective pitch/yaw vane vectoring limits (±20°, 80°/s).",
        },
        sl_mil_net_n=48900.0,
        sl_ab_net_n=71200.0,
        sl_idle_n=2800.0,
        sl_mdot_mil_kgs=64.4,
        sfc_mil_kg_ns=2.30e-5,
        ab_extra_fuel_kgs=2.15,
        inlet_point=[2.65, 0.95, 0.25],
        hinge_point=[-5.45, 0.68, 0.05],
        rotor_inertia=6.8,
        rotor_max_rpm=16800.0,
        nozzle_axes=[
            {
                "name": "pitch",
                "axis": [0.0, 1.0, 0.0],
                "minRad": r8(-20.0 * DEG2RAD),
                "maxRad": r8(20.0 * DEG2RAD),
                "maxRateRadPerSec": r8(80.0 * DEG2RAD),
                "tauSec": 0.035,
            },
            {
                "name": "yaw",
                "axis": [0.0, 0.0, 1.0],
                "minRad": r8(-20.0 * DEG2RAD),
                "maxRad": r8(20.0 * DEG2RAD),
                "maxRateRadPerSec": r8(80.0 * DEG2RAD),
                "tauSec": 0.035,
            },
        ],
        cone_limit_rad=20.0 * DEG2RAD,
        k_loss=0.12,
    )
    emit("engines/f404_harv_vanes.json", f404)

    # 2c. al41f1s_canted (单平面外倾 32° 矢量喷口；双发镜像轴在 su35_illustrative.json 中分别覆写)
    cant_rad = 32.0 * DEG2RAD
    al41 = generate_turbofan_engine(
        engine_id="al41f1s_canted",
        fidelity="illustrative",
        provenance={
            "sourceTitle": "Illustrative AL-41F1S-Class Afterburning Turbofan with 32-deg Canted Single-Plane Nozzle",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (illustrative twin-engine canted TVC propulsion model)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Deterministic parametric F_gross/mdot_air tables with single-plane canted hinge axis (+/-15 deg, 60 deg/s).",
        },
        sl_mil_net_n=86300.0,
        sl_ab_net_n=142200.0,
        sl_idle_n=4800.0,
        sl_mdot_mil_kgs=118.0,
        sfc_mil_kg_ns=2.12e-5,
        ab_extra_fuel_kgs=4.1,
        inlet_point=[2.90, 1.15, 0.55],
        hinge_point=[-6.20, 1.15, 0.08],
        rotor_inertia=14.0,
        rotor_max_rpm=13000.0,
        nozzle_axes=[
            {
                "name": "canted_32deg",
                "axis": [0.0, r8(math.cos(cant_rad)), r8(math.sin(cant_rad))],
                "minRad": r8(-15.0 * DEG2RAD),
                "maxRad": r8(15.0 * DEG2RAD),
                "maxRateRadPerSec": r8(60.0 * DEG2RAD),
                "tauSec": 0.035,
            }
        ],
        cone_limit_rad=None,
        k_loss=0.07,
    )
    emit("engines/al41f1s_canted.json", al41)

    # 2d. sr_tvc_motor (通用近距高敏捷固体火箭 + 4 片十字燃气舵)
    sr_motor = {
        "schemaVersion": "1.0.0",
        "id": "sr_tvc_motor",
        "type": "engine",
        "kind": "solid_rocket",
        "units": "SI",
        "fidelity": "illustrative",
        "provenance": {
            "sourceTitle": "Generic Short-Range High-Agility Solid Rocket Motor with Cruciform Jet Vanes",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (generic educational supersonic test-vehicle motor)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Illustrative single-stage solid rocket thrust/mass-flow schedule with 4 cruciform jet vanes (3.5% intrinsic loss, 20 deg stall, zero force at burnout).",
            "notes": "Generic educational parameter set; not modeled after any real-world weapon.",
        },
        "Ae": 0.0095,
        "nozzleExitPointM": [-1.42, 0.0, 0.0],
        "thrustLineAngles": {"pitchRad": 0.0, "yawRad": 0.0},
        "burnTimeSec": 3.2,
        "initialPropellantMassKg": 28.0,
        "timeGridSec": [0.0, 0.05, 0.4, 2.6, 3.05, 3.2],
        "seaLevelThrustN": [0.0, 23500.0, 24000.0, 21500.0, 9000.0, 0.0],
        "massFlowRateKgS": [0.0, 9.6, 9.8, 8.9, 3.8, 0.0],
        "propellantSchedule": {
            "fractionGrid": [0.0, 0.25, 0.5, 0.75, 1.0],
            "cgXM": [-0.35, -0.35, -0.35, -0.35, -0.35],
            "cgYM": [0.0, 0.0, 0.0, 0.0, 0.0],
            "cgZM": [0.0, 0.0, 0.0, 0.0, 0.0],
            "ixxKgM2": [0.0, 0.015, 0.032, 0.050, 0.068],
            "iyyKgM2": [0.0, 0.85, 1.80, 2.80, 3.85],
            "izzKgM2": [0.0, 0.85, 1.80, 2.80, 3.85],
        },
        "jetVanes": {
            "id": "sr_cruciform_vanes",
            "intrinsicLossFraction": 0.035,
            "nozzlePointM": [-1.42, 0.0, 0.0],
            "zeroWhenBurnout": True,
            "vanes": [
                {
                    "name": "vane_top",
                    "positionM": [-1.45, 0.0, -0.06],
                    "forceAxis": [0.0, 1.0, 0.0],
                    "liftGainK": 0.14,
                    "inducedDragGain": 0.07,
                    "stallAngleRad": r8(20.0 * DEG2RAD),
                    "postStallFloorRatio": 0.65,
                    "actuator": {
                        "minPos": r8(-25.0 * DEG2RAD),
                        "maxPos": r8(25.0 * DEG2RAD),
                        "maxRate": r8(220.0 * DEG2RAD),
                        "tauSec": 0.012,
                    },
                },
                {
                    "name": "vane_bottom",
                    "positionM": [-1.45, 0.0, 0.06],
                    "forceAxis": [0.0, 1.0, 0.0],
                    "liftGainK": 0.14,
                    "inducedDragGain": 0.07,
                    "stallAngleRad": r8(20.0 * DEG2RAD),
                    "postStallFloorRatio": 0.65,
                    "actuator": {
                        "minPos": r8(-25.0 * DEG2RAD),
                        "maxPos": r8(25.0 * DEG2RAD),
                        "maxRate": r8(220.0 * DEG2RAD),
                        "tauSec": 0.012,
                    },
                },
                {
                    "name": "vane_right",
                    "positionM": [-1.45, 0.06, 0.0],
                    "forceAxis": [0.0, 0.0, 1.0],
                    "liftGainK": 0.14,
                    "inducedDragGain": 0.07,
                    "stallAngleRad": r8(20.0 * DEG2RAD),
                    "postStallFloorRatio": 0.65,
                    "actuator": {
                        "minPos": r8(-25.0 * DEG2RAD),
                        "maxPos": r8(25.0 * DEG2RAD),
                        "maxRate": r8(220.0 * DEG2RAD),
                        "tauSec": 0.012,
                    },
                },
                {
                    "name": "vane_left",
                    "positionM": [-1.45, -0.06, 0.0],
                    "forceAxis": [0.0, 0.0, 1.0],
                    "liftGainK": 0.14,
                    "inducedDragGain": 0.07,
                    "stallAngleRad": r8(20.0 * DEG2RAD),
                    "postStallFloorRatio": 0.65,
                    "actuator": {
                        "minPos": r8(-25.0 * DEG2RAD),
                        "maxPos": r8(25.0 * DEG2RAD),
                        "maxRate": r8(220.0 * DEG2RAD),
                        "tauSec": 0.012,
                    },
                },
            ],
        },
    }
    emit("engines/sr_tvc_motor.json", sr_motor)

    # 2e. mr_glide_motor (通用中距双推力助推-续航固体火箭)
    mr_motor = {
        "schemaVersion": "1.0.0",
        "id": "mr_glide_motor",
        "type": "engine",
        "kind": "solid_rocket",
        "units": "SI",
        "fidelity": "illustrative",
        "provenance": {
            "sourceTitle": "Generic Medium-Range Dual-Thrust Solid Rocket Motor",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (generic educational supersonic glide-vehicle motor)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Illustrative boost-sustain dual-thrust curve (4.0s boost + 7.0s sustain) with exit area Ae for altitude back-pressure compensation.",
            "notes": "Generic educational parameter set; not modeled after any real-world weapon.",
        },
        "Ae": 0.016,
        "nozzleExitPointM": [-1.82, 0.0, 0.0],
        "thrustLineAngles": {"pitchRad": 0.0, "yawRad": 0.0},
        "burnTimeSec": 11.0,
        "initialPropellantMassKg": 72.0,
        "timeGridSec": [0.0, 0.08, 3.8, 4.1, 10.6, 11.0],
        "seaLevelThrustN": [0.0, 28000.0, 27200.0, 8600.0, 8200.0, 0.0],
        "massFlowRateKgS": [0.0, 11.4, 11.1, 3.6, 3.4, 0.0],
        "propellantSchedule": {
            "fractionGrid": [0.0, 0.25, 0.5, 0.75, 1.0],
            "cgXM": [-0.45, -0.42, -0.38, -0.34, -0.30],
            "cgYM": [0.0, 0.0, 0.0, 0.0, 0.0],
            "cgZM": [0.0, 0.0, 0.0, 0.0, 0.0],
            "ixxKgM2": [0.0, 0.07, 0.14, 0.22, 0.30],
            "iyyKgM2": [0.0, 3.6, 7.6, 11.8, 16.4],
            "izzKgM2": [0.0, 3.6, 7.6, 11.8, 16.4],
        },
    }
    emit("engines/mr_glide_motor.json", mr_motor)

    # =========================================================================
    # 3. 战机整机资产 (assets/airframes/)
    # =========================================================================

    # 3a. f16_baseline (NASA TP-1538 Table I 真实重量/惯量/几何)
    # 骨架 7095.4 kg + 前/后主油箱各 1100 kg = 9295.4 kg (20,500 lb)，合成质心精确位于 [0, 0, 0] (0.35 cbar)
    f16_airframe = {
        "schemaVersion": "1.0.0",
        "id": "f16_baseline",
        "name": "F-16A/C Baseline (NASA TP-1538 + Synthetic Supersonic)",
        "type": "airframe",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": SIGN_CONVENTIONS,
        "fidelity": "wind_tunnel",
        "provenance": {
            "sourceTitle": "NASA TP-1538 Table I Mass/Inertia/Geometry + F110 Parametric + Synthetic Supersonic Layer",
            "sourceUrl": "https://ntrs.nasa.gov/citations/19800005879",
            "license": "U.S. Government Public Domain (NASA TP-1538) + MIT (tables & extension)",
            "sourceSha256": "ac0b77fbff4032a67dea2f11601388ee62f96935944687e41e40b851157be85a",
            "transcriptionMethod": "Transcribed directly from NASA TP-1538 Table I (91,188 N weight, Ixx=12875, Iyy=75674, Izz=85552, Ixz=1331 kg*m^2, S=27.87 m^2, b=9.144 m, cbar=3.45 m).",
        },
        "integrationDtSec": 0.005,
        "refGeometry": {"S": 27.870912, "b": 9.144, "cbar": 3.450336},
        "momentRef": [0.0, 0.0, 0.0],
        "airframeMass": {
            "id": "f16_structure",
            "massKg": 7095.4,
            "positionM": [0.0, 0.0, 0.0],
            "inertia": {
                "ixx": 12435.0,
                "iyy": 71354.0,
                "izz": 81232.0,
                "ixy": 0.0,
                "ixz": 1331.0,
                "iyz": 0.0,
            },
        },
        "fuelTanks": [
            {
                "id": "fuel_fwd",
                "initialMassKg": 1100.0,
                "maxMassKg": 1600.0,
                "positionM": [1.35, 0.0, 0.0],
                "fullInertia": {"ixx": 220.0, "iyy": 156.0, "izz": 156.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "burnPriority": 1,
                "emptyCutoffKg": 0.05,
            },
            {
                "id": "fuel_aft",
                "initialMassKg": 1100.0,
                "maxMassKg": 1600.0,
                "positionM": [-1.35, 0.0, 0.0],
                "fullInertia": {"ixx": 220.0, "iyy": 156.0, "izz": 156.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "burnPriority": 1,
                "emptyCutoffKg": 0.05,
            },
        ],
        "hardpoints": [
            {
                "id": "wingtip_left",
                "positionM": [-0.60, -4.57, 0.05],
                "massKg": 85.0,
                "inertia": {"ixx": 0.25, "iyy": 42.0, "izz": 42.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "attached": False,
                "cdSubsonic": 0.0022,
                "cdTransonicPeak": 0.0045,
                "cdSupersonic": 0.0032,
            },
            {
                "id": "wingtip_right",
                "positionM": [-0.60, 4.57, 0.05],
                "massKg": 85.0,
                "inertia": {"ixx": 0.25, "iyy": 42.0, "izz": 42.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "attached": False,
                "cdSubsonic": 0.0022,
                "cdTransonicPeak": 0.0045,
                "cdSupersonic": 0.0032,
            },
        ],
        "aeroTableRefs": {
            "primary": "f16_tp1538_subsonic",
            "supersonicExtension": "f16_synthetic_supersonic",
        },
        "fallback": {
            "CD90": 1.80,
            "CNmax": 1.85,
            "cx0": 0.025,
            "cyMax": 1.40,
            "clpSat": -0.35,
            "cmqSat": -5.0,
            "cnrSat": -0.32,
            "vMinMS": 15.0,
            "cpVsAlpha": [
                [0.0, -0.05],
                [r8(30.0 * DEG2RAD), -0.15],
                [r8(60.0 * DEG2RAD), -0.22],
                [r8(90.0 * DEG2RAD), -0.25],
            ],
            "strips": [
                {"pos": [-0.30, -2.5, 0.0], "chord": 3.0, "span": 3.5, "cla": 3.2, "normalAxis": "z"},
                {"pos": [-0.30, 2.5, 0.0], "chord": 3.0, "span": 3.5, "cla": 3.2, "normalAxis": "z"},
                {"pos": [-4.40, 0.0, -0.1], "chord": 1.8, "span": 4.2, "cla": 3.0, "normalAxis": "z"},
                {"pos": [-4.30, 0.0, -1.6], "chord": 2.1, "span": 2.8, "cla": 2.8, "normalAxis": "y"},
            ],
        },
        "groundEffect": {
            "e": 0.80,
            "AR": 3.0,
            "kDownwash": 0.08,
            "etaMin": 0.16,
            "alphaStallStartRad": r8(14.0 * DEG2RAD),
            "alphaStallFullRad": r8(24.0 * DEG2RAD),
        },
        "actuators": {
            "elevator": {
                "minPos": r8(-25.0 * DEG2RAD),
                "maxPos": r8(25.0 * DEG2RAD),
                "maxRate": r8(60.0 * DEG2RAD),
                "tauSec": 0.0495,
                "allowDiscreteFallback": False,
            },
            "aileron": {
                "minPos": r8(-21.5 * DEG2RAD),
                "maxPos": r8(21.5 * DEG2RAD),
                "maxRate": r8(80.0 * DEG2RAD),
                "tauSec": 0.0495,
                "allowDiscreteFallback": False,
            },
            "rudder": {
                "minPos": r8(-30.0 * DEG2RAD),
                "maxPos": r8(30.0 * DEG2RAD),
                "maxRate": r8(120.0 * DEG2RAD),
                "tauSec": 0.0495,
                "allowDiscreteFallback": False,
            },
        },
        "engines": [
            {
                "mountId": "center",
                "engineRef": "f110_aven_parametric",
            }
        ],
        "landingGear": make_tricycle_gear(9295.4, 3.60, -0.65, 1.25, 0.45, 1.55),
        "imuPosition": [1.85, 0.0, -0.15],
        "nzLimit": {"positiveG": 9.0, "negativeG": -3.0},
    }
    emit("airframes/f16_baseline.json", f16_airframe)

    # 3b. fa18_harv_tvc (NASA TM-107601 Table 3.3 & 3.5 真实几何/重量/惯量 + 方案 A illustrative 气动表)
    # 33,310 lb = 15,109.16 kg; Ixx=23000*1.355818=31184, Iyy=151293*1.355818=205126, Izz=169945*1.355818=230414, Ixz=-2971*1.355818=-4028
    fa18_airframe = {
        "schemaVersion": "1.0.0",
        "id": "fa18_harv_tvc",
        "name": "F/A-18 HARV (NASA TM-107601 Mass/TVCS + Illustrative Aero Table)",
        "type": "airframe",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": SIGN_CONVENTIONS,
        "fidelity": "illustrative",
        "provenance": {
            "sourceTitle": "NASA TM-107601 Table 3.3/3.5 Mass, Geometry & TVCS Specs + Illustrative Aero Table (Option A)",
            "sourceUrl": "https://ntrs.nasa.gov/api/citations/19920024293/downloads/19920024293.txt",
            "license": "U.S. Government Public Domain (NASA TM-107601) + Project MIT (illustrative aero)",
            "sourceSha256": "9b656e78b7f19b3940cb243dae8be6fd3c626bd68d18b49d039e97440bfad230",
            "transcriptionMethod": "Weight (33,310 lb -> 15,109.2 kg), Ixx/Iyy/Izz/Ixz, wing geometry (400 ft^2, 37.42 ft, 11.52 ft), and stabilator/TVCS limits transcribed from NASA TM-107601; aero table explicitly tagged illustrative per Option A.",
        },
        "integrationDtSec": 0.005,
        "refGeometry": {"S": 37.161216, "b": 11.405616, "cbar": 3.511296},
        "momentRef": [0.0, 0.0, 0.0],
        "airframeMass": {
            "id": "fa18_harv_structure",
            "massKg": 11909.2,
            "positionM": [0.0, 0.0, 0.0],
            "inertia": {
                "ixx": 30484.0,
                "iyy": 197466.0,
                "izz": 222754.0,
                "ixy": 0.0,
                "ixz": -4028.0,
                "iyz": 0.0,
            },
        },
        "fuelTanks": [
            {
                "id": "harv_fuel_fwd",
                "initialMassKg": 1600.0,
                "maxMassKg": 2400.0,
                "positionM": [1.50, 0.0, 0.0],
                "fullInertia": {"ixx": 350.0, "iyy": 230.0, "izz": 230.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "burnPriority": 1,
                "emptyCutoffKg": 0.05,
            },
            {
                "id": "harv_fuel_aft",
                "initialMassKg": 1600.0,
                "maxMassKg": 2400.0,
                "positionM": [-1.50, 0.0, 0.0],
                "fullInertia": {"ixx": 350.0, "iyy": 230.0, "izz": 230.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "burnPriority": 1,
                "emptyCutoffKg": 0.05,
            },
        ],
        "hardpoints": [],
        "aeroTableRefs": {
            "primary": "fa18_harv_nasa",
        },
        "fallback": {
            "CD90": 1.85,
            "CNmax": 1.90,
            "cx0": 0.028,
            "cyMax": 1.45,
            "clpSat": -0.38,
            "cmqSat": -6.0,
            "cnrSat": -0.34,
            "vMinMS": 15.0,
            "cpVsAlpha": [
                [0.0, -0.05],
                [r8(35.0 * DEG2RAD), -0.14],
                [r8(70.0 * DEG2RAD), -0.22],
                [r8(90.0 * DEG2RAD), -0.26],
            ],
            "strips": [
                {"pos": [-0.25, -3.1, 0.0], "chord": 3.2, "span": 4.5, "cla": 3.4, "normalAxis": "z"},
                {"pos": [-0.25, 3.1, 0.0], "chord": 3.2, "span": 4.5, "cla": 3.4, "normalAxis": "z"},
                {"pos": [-5.20, 0.0, 0.0], "chord": 2.0, "span": 5.0, "cla": 3.1, "normalAxis": "z"},
                {"pos": [-4.80, -1.1, -1.5], "chord": 2.0, "span": 2.5, "cla": 2.7, "normalAxis": "y"},
                {"pos": [-4.80, 1.1, -1.5], "chord": 2.0, "span": 2.5, "cla": 2.7, "normalAxis": "y"},
            ],
        },
        "groundEffect": {
            "e": 0.80,
            "AR": 3.5,
            "kDownwash": 0.09,
            "etaMin": 0.15,
            "alphaStallStartRad": r8(15.0 * DEG2RAD),
            "alphaStallFullRad": r8(26.0 * DEG2RAD),
        },
        "actuators": {
            "elevator": {
                "minPos": r8(-24.0 * DEG2RAD),
                "maxPos": r8(10.5 * DEG2RAD),
                "maxRate": r8(40.0 * DEG2RAD),
                "tauSec": 0.045,
                "allowDiscreteFallback": False,
            },
            "aileron": {
                "minPos": r8(-25.0 * DEG2RAD),
                "maxPos": r8(25.0 * DEG2RAD),
                "maxRate": r8(100.0 * DEG2RAD),
                "tauSec": 0.040,
                "allowDiscreteFallback": False,
            },
            "rudder": {
                "minPos": r8(-30.0 * DEG2RAD),
                "maxPos": r8(30.0 * DEG2RAD),
                "maxRate": r8(61.0 * DEG2RAD),
                "tauSec": 0.045,
                "allowDiscreteFallback": False,
            },
        },
        "engines": [
            {
                "mountId": "left",
                "engineRef": "f404_harv_vanes",
                "inletPointOverride": [2.65, -0.95, 0.25],
                "hingePointOverride": [-5.45, -0.68, 0.05],
                "spinDirOverride": 1,
            },
            {
                "mountId": "right",
                "engineRef": "f404_harv_vanes",
                "inletPointOverride": [2.65, 0.95, 0.25],
                "hingePointOverride": [-5.45, 0.68, 0.05],
                "spinDirOverride": -1,
            },
        ],
        "landingGear": make_tricycle_gear(15109.2, 4.40, -0.75, 1.55, 0.55, 1.65),
        "imuPosition": [2.30, 0.0, -0.20],
        "nzLimit": {"positiveG": 7.5, "negativeG": -3.0},
    }
    emit("airframes/fa18_harv_tvc.json", fa18_airframe)

    # 3c. su35_illustrative (双发外倾 32° 单平面喷口)
    su35_airframe = {
        "schemaVersion": "1.0.0",
        "id": "su35_illustrative",
        "name": "Su-35S Illustrative (Dual 32-deg Canted Single-Plane TVC)",
        "type": "airframe",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": SIGN_CONVENTIONS,
        "fidelity": "illustrative",
        "provenance": {
            "sourceTitle": "Illustrative Twin-Engine Canted-32deg Single-Plane TVC Fighter Configuration",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (illustrative engineering demonstration)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Explicitly illustrative twin-engine geometry featuring mirrored +/-32 deg canted single-plane nozzles (control effectiveness matrix rank 2).",
        },
        "integrationDtSec": 0.005,
        "refGeometry": {"S": 62.0, "b": 14.7, "cbar": 4.65},
        "momentRef": [0.0, 0.0, 0.0],
        "airframeMass": {
            "id": "su35_structure",
            "massKg": 18500.0,
            "positionM": [0.0, 0.0, 0.0],
            "inertia": {
                "ixx": 64000.0,
                "iyy": 295000.0,
                "izz": 345000.0,
                "ixy": 0.0,
                "ixz": 2800.0,
                "iyz": 0.0,
            },
        },
        "fuelTanks": [
            {
                "id": "su35_fuel_fwd",
                "initialMassKg": 2500.0,
                "maxMassKg": 5500.0,
                "positionM": [1.80, 0.0, 0.0],
                "fullInertia": {"ixx": 850.0, "iyy": 600.0, "izz": 600.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "burnPriority": 1,
                "emptyCutoffKg": 0.05,
            },
            {
                "id": "su35_fuel_aft",
                "initialMassKg": 2500.0,
                "maxMassKg": 5500.0,
                "positionM": [-1.80, 0.0, 0.0],
                "fullInertia": {"ixx": 850.0, "iyy": 600.0, "izz": 600.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "burnPriority": 1,
                "emptyCutoffKg": 0.05,
            },
        ],
        "hardpoints": [
            {
                "id": "pylon_left_outboard",
                "positionM": [-0.80, -4.80, 0.35],
                "massKg": 180.0,
                "inertia": {"ixx": 0.9, "iyy": 140.0, "izz": 140.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "attached": False,
                "cdSubsonic": 0.0020,
                "cdTransonicPeak": 0.0040,
                "cdSupersonic": 0.0028,
            },
            {
                "id": "pylon_right_outboard",
                "positionM": [-0.80, 4.80, 0.35],
                "massKg": 180.0,
                "inertia": {"ixx": 0.9, "iyy": 140.0, "izz": 140.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
                "attached": False,
                "cdSubsonic": 0.0020,
                "cdTransonicPeak": 0.0040,
                "cdSupersonic": 0.0028,
            },
        ],
        "aeroTableRefs": {
            "primary": "su35_illustrative",
        },
        "fallback": {
            "CD90": 1.85,
            "CNmax": 1.90,
            "cx0": 0.024,
            "cyMax": 1.45,
            "clpSat": -0.36,
            "cmqSat": -5.8,
            "cnrSat": -0.34,
            "vMinMS": 15.0,
            "cpVsAlpha": [
                [0.0, -0.05],
                [r8(35.0 * DEG2RAD), -0.15],
                [r8(70.0 * DEG2RAD), -0.22],
                [r8(90.0 * DEG2RAD), -0.26],
            ],
            "strips": [
                {"pos": [-0.30, -4.0, 0.0], "chord": 4.2, "span": 5.8, "cla": 3.3, "normalAxis": "z"},
                {"pos": [-0.30, 4.0, 0.0], "chord": 4.2, "span": 5.8, "cla": 3.3, "normalAxis": "z"},
                {"pos": [-6.50, 0.0, 0.0], "chord": 2.4, "span": 6.4, "cla": 3.1, "normalAxis": "z"},
                {"pos": [-6.20, -1.6, -1.8], "chord": 2.3, "span": 3.0, "cla": 2.8, "normalAxis": "y"},
                {"pos": [-6.20, 1.6, -1.8], "chord": 2.3, "span": 3.0, "cla": 2.8, "normalAxis": "y"},
            ],
        },
        "groundEffect": {
            "e": 0.80,
            "AR": 3.48,
            "kDownwash": 0.09,
            "etaMin": 0.14,
            "alphaStallStartRad": r8(15.0 * DEG2RAD),
            "alphaStallFullRad": r8(26.0 * DEG2RAD),
        },
        "actuators": {
            "elevator": {
                "minPos": r8(-25.0 * DEG2RAD),
                "maxPos": r8(25.0 * DEG2RAD),
                "maxRate": r8(60.0 * DEG2RAD),
                "tauSec": 0.045,
                "allowDiscreteFallback": False,
            },
            "aileron": {
                "minPos": r8(-25.0 * DEG2RAD),
                "maxPos": r8(25.0 * DEG2RAD),
                "maxRate": r8(80.0 * DEG2RAD),
                "tauSec": 0.045,
                "allowDiscreteFallback": False,
            },
            "rudder": {
                "minPos": r8(-28.0 * DEG2RAD),
                "maxPos": r8(28.0 * DEG2RAD),
                "maxRate": r8(90.0 * DEG2RAD),
                "tauSec": 0.045,
                "allowDiscreteFallback": False,
            },
        },
        "engines": [
            {
                "mountId": "left",
                "engineRef": "al41f1s_canted",
                "inletPointOverride": [2.90, -1.15, 0.55],
                "hingePointOverride": [-6.20, -1.15, 0.08],
                "nozzleAxesOverride": [
                    {
                        "name": "canted_left_32deg",
                        "axis": [0.0, r8(math.cos(cant_rad)), r8(-math.sin(cant_rad))],
                        "minRad": r8(-15.0 * DEG2RAD),
                        "maxRad": r8(15.0 * DEG2RAD),
                        "maxRateRadPerSec": r8(60.0 * DEG2RAD),
                        "tauSec": 0.035,
                    }
                ],
                "spinDirOverride": 1,
            },
            {
                "mountId": "right",
                "engineRef": "al41f1s_canted",
                "inletPointOverride": [2.90, 1.15, 0.55],
                "hingePointOverride": [-6.20, 1.15, 0.08],
                "nozzleAxesOverride": [
                    {
                        "name": "canted_right_32deg",
                        "axis": [0.0, r8(math.cos(cant_rad)), r8(math.sin(cant_rad))],
                        "minRad": r8(-15.0 * DEG2RAD),
                        "maxRad": r8(15.0 * DEG2RAD),
                        "maxRateRadPerSec": r8(60.0 * DEG2RAD),
                        "tauSec": 0.035,
                    }
                ],
                "spinDirOverride": -1,
            },
        ],
        "landingGear": make_tricycle_gear(23500.0, 5.20, -0.95, 2.10, 0.65, 1.85),
        "imuPosition": [3.00, 0.0, -0.20],
        "nzLimit": {"positiveG": 9.0, "negativeG": -3.0},
    }
    emit("airframes/su35_illustrative.json", su35_airframe)

    # =========================================================================
    # 4. 通用示意超声速验证弹资产 (assets/vehicles/)
    # =========================================================================

    # 4a. generic_sr_tvc_vehicle
    d_sr = 0.13
    ar_sr = math.pi * d_sr * d_sr / 4.0
    sr_vehicle = {
        "schemaVersion": "1.0.0",
        "id": "generic_sr_tvc_vehicle",
        "name": "Generic Short-Range TVC Supersonic Test Vehicle (Illustrative)",
        "type": "vehicle",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": SIGN_CONVENTIONS,
        "fidelity": "illustrative",
        "provenance": {
            "sourceTitle": "Generic Educational Short-Range Jet-Vane Supersonic Test Vehicle",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (educational 6-DOF guidance/autopilot testbed; not modeled after any real weapon)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Parametric slender-body Jorgensen + Nielsen aerodynamic model with dual power-on/power-off C_A(M) curves and cruciform jet vanes.",
        },
        "integrationDtSec": 0.0025,  # 400Hz
        "refGeometry": {"S": r8(ar_sr), "b": d_sr, "cbar": d_sr, "d": d_sr},
        "momentRef": [0.0, 0.0, 0.0],
        "airframeMass": {
            "id": "sr_body_structure",
            "massKg": 57.0,
            "positionM": [0.15, 0.0, 0.0],
            "inertia": {"ixx": 0.14, "iyy": 38.0, "izz": 38.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
        },
        "propellantMass": {
            "id": "sr_propellant",
            "initialMassKg": 28.0,
            "maxMassKg": 28.0,
            "positionM": [-0.35, 0.0, 0.0],
            "fullInertia": {"ixx": 0.068, "iyy": 3.85, "izz": 3.85, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
            "emptyCutoffKg": 0.01,
        },
        "slenderBodyAero": {
            "baseAreaM2": r8(ar_sr),
            "refAreaM2": r8(ar_sr),
            "planformAreaM2": r8(d_sr * 2.85 * 0.92),
            "etaCrossflow": 0.68,
            "bodyCpFromRefM": 0.18,
            "finSet": {
                "exposedAreaM2": 0.065,
                "aspectRatio": 2.2,
                "halfChordSweepRad": r8(25.0 * DEG2RAD),
                "cpFromRefM": -1.18,
                "kWingOnBody": 1.25,
                "kBodyOnWing": 0.35,
                "kControlTotal": 1.35,
                "finControlAreaRatio": 0.45,
                "rollMomentArmM": 0.16,
            },
            "machGrid": [0.0, 0.6, 0.9, 1.05, 1.3, 2.0, 3.0, 4.0],
            "caPowerOn": [0.22, 0.24, 0.36, 0.56, 0.48, 0.35, 0.28, 0.24],
            "caPowerOff": [0.34, 0.38, 0.54, 0.78, 0.66, 0.49, 0.38, 0.32],
            "clp": -8.5,
            "cmq": -420.0,
            "cnr": -420.0,
            "vMinMS": 20.0,
        },
        "finActuators": {
            "pitch": {
                "minPos": r8(-25.0 * DEG2RAD),
                "maxPos": r8(25.0 * DEG2RAD),
                "maxRate": r8(280.0 * DEG2RAD),
                "tauSec": 0.012,  # >= 4 * 0.0025 = 0.010s
                "allowDiscreteFallback": False,
            },
            "yaw": {
                "minPos": r8(-25.0 * DEG2RAD),
                "maxPos": r8(25.0 * DEG2RAD),
                "maxRate": r8(280.0 * DEG2RAD),
                "tauSec": 0.012,
                "allowDiscreteFallback": False,
            },
            "roll": {
                "minPos": r8(-20.0 * DEG2RAD),
                "maxPos": r8(20.0 * DEG2RAD),
                "maxRate": r8(280.0 * DEG2RAD),
                "tauSec": 0.012,
                "allowDiscreteFallback": False,
            },
        },
        "engineRef": "sr_tvc_motor",
        "trackerSensor": {
            "fidelityTier": "T1",
            "fovRad": r8(5.0 * DEG2RAD),
            "gimbalLimitRad": r8(75.0 * DEG2RAD),
            "maxTrackRateRadS": r8(60.0 * DEG2RAD),
            "noiseStdRad": 0.0015,
            "radomeSlope": -0.015,
            "lockRangeM": 15000.0,
            "minBlindRangeM": 40.0,
        },
        "launchDynamics": {
            "railLengthM": 2.2,
            "ejectionImpulseNs": 0.0,
            "guidanceInhibitSec": 0.25,
        },
        "imuPosition": [0.42, 0.0, 0.0],
        "nzLimit": {"positiveG": 40.0, "negativeG": -40.0},
    }
    emit("vehicles/generic_sr_tvc_vehicle.json", sr_vehicle)

    # 4b. generic_mr_glide_vehicle
    d_mr = 0.18
    ar_mr = math.pi * d_mr * d_mr / 4.0
    mr_vehicle = {
        "schemaVersion": "1.0.0",
        "id": "generic_mr_glide_vehicle",
        "name": "Generic Medium-Range Dual-Thrust Supersonic Glide Vehicle (Illustrative)",
        "type": "vehicle",
        "units": "SI",
        "angleUnit": "rad",
        "axes": "body",
        "signConventions": SIGN_CONVENTIONS,
        "fidelity": "illustrative",
        "provenance": {
            "sourceTitle": "Generic Educational Medium-Range Dual-Thrust Supersonic Glide Test Vehicle",
            "sourceUrl": "scripts/gen-assets/generate_all.py",
            "license": "Project MIT (educational 6-DOF lofted-glide/autopilot testbed; not modeled after any real weapon)",
            "sourceSha256": "deterministic-generated-from-script",
            "transcriptionMethod": "Parametric slender-body Jorgensen + Nielsen aerodynamic model with dual power-on/power-off C_A(M) curves and dual-thrust rocket motor.",
        },
        "integrationDtSec": 0.0025,  # 400Hz
        "refGeometry": {"S": r8(ar_mr), "b": d_mr, "cbar": d_mr, "d": d_mr},
        "momentRef": [0.0, 0.0, 0.0],
        "airframeMass": {
            "id": "mr_body_structure",
            "massKg": 108.0,
            "positionM": [0.22, 0.0, 0.0],
            "inertia": {"ixx": 0.48, "iyy": 118.0, "izz": 118.0, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
        },
        "propellantMass": {
            "id": "mr_propellant",
            "initialMassKg": 72.0,
            "maxMassKg": 72.0,
            "positionM": [-0.30, 0.0, 0.0],
            "fullInertia": {"ixx": 0.30, "iyy": 16.4, "izz": 16.4, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
            "emptyCutoffKg": 0.02,
        },
        "slenderBodyAero": {
            "baseAreaM2": r8(ar_mr),
            "refAreaM2": r8(ar_mr),
            "planformAreaM2": r8(d_mr * 3.65 * 0.93),
            "etaCrossflow": 0.70,
            "bodyCpFromRefM": 0.25,
            "finSet": {
                "exposedAreaM2": 0.115,
                "aspectRatio": 2.4,
                "halfChordSweepRad": r8(28.0 * DEG2RAD),
                "cpFromRefM": -1.52,
                "kWingOnBody": 1.28,
                "kBodyOnWing": 0.36,
                "kControlTotal": 1.38,
                "finControlAreaRatio": 0.42,
                "rollMomentArmM": 0.22,
            },
            "machGrid": [0.0, 0.6, 0.9, 1.05, 1.4, 2.2, 3.5, 5.0],
            "caPowerOn": [0.20, 0.22, 0.34, 0.52, 0.43, 0.31, 0.24, 0.20],
            "caPowerOff": [0.33, 0.37, 0.53, 0.76, 0.63, 0.46, 0.35, 0.29],
            "clp": -9.5,
            "cmq": -540.0,
            "cnr": -540.0,
            "vMinMS": 25.0,
        },
        "finActuators": {
            "pitch": {
                "minPos": r8(-22.0 * DEG2RAD),
                "maxPos": r8(22.0 * DEG2RAD),
                "maxRate": r8(220.0 * DEG2RAD),
                "tauSec": 0.015,
                "allowDiscreteFallback": False,
            },
            "yaw": {
                "minPos": r8(-22.0 * DEG2RAD),
                "maxPos": r8(22.0 * DEG2RAD),
                "maxRate": r8(220.0 * DEG2RAD),
                "tauSec": 0.015,
                "allowDiscreteFallback": False,
            },
            "roll": {
                "minPos": r8(-18.0 * DEG2RAD),
                "maxPos": r8(18.0 * DEG2RAD),
                "maxRate": r8(220.0 * DEG2RAD),
                "tauSec": 0.015,
                "allowDiscreteFallback": False,
            },
        },
        "engineRef": "mr_glide_motor",
        "trackerSensor": {
            "fidelityTier": "T1",
            "fovRad": r8(4.0 * DEG2RAD),
            "gimbalLimitRad": r8(55.0 * DEG2RAD),
            "maxTrackRateRadS": r8(40.0 * DEG2RAD),
            "noiseStdRad": 0.0012,
            "radomeSlope": -0.020,
            "lockRangeM": 45000.0,
            "minBlindRangeM": 80.0,
        },
        "launchDynamics": {
            "railLengthM": 0.0,
            "ejectionImpulseNs": 650.0,
            "guidanceInhibitSec": 0.40,
        },
        "imuPosition": [0.65, 0.0, 0.0],
        "nzLimit": {"positiveG": 30.0, "negativeG": -30.0},
    }
    emit("vehicles/generic_mr_glide_vehicle.json", mr_vehicle)

    # =========================================================================
    # 5. 出处与校验和清单 (assets/PROVENANCE_MANIFEST.json)
    # =========================================================================
    manifest = {
        "schemaVersion": "1.0.0",
        "generatorScript": "scripts/gen-assets/generate_all.py",
        "windTunnelSources": [
            {
                "assetPath": "assets/aerotables/f16_tp1538_subsonic.json",
                "originalReport": "NASA TP-1538 (Nguyen et al., Dec 1979)",
                "ntrsUrl": "https://ntrs.nasa.gov/api/citations/19800005879/downloads/19800005879.txt",
                "ntrsSha256": "ac0b77fbff4032a67dea2f11601388ee62f96935944687e41e40b851157be85a",
                "digitalSourceUrl": "https://raw.githubusercontent.com/isrlab/F16Model.jl/master/src/data/F16AeroData.h5",
                "digitalSourceLicense": "MIT License (Texas A&M ISRL)",
                "digitalSourceSha256": sha256_file(h5_path),
            }
        ],
        "assets": manifest_entries,
    }
    write_json(assets_dir / "PROVENANCE_MANIFEST.json", manifest)
    print(f"Generated {len(manifest_entries)} JSON assets + PROVENANCE_MANIFEST.json successfully.")


if __name__ == "__main__":
    main()
