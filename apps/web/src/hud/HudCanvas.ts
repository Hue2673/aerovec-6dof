import type { FidelityTag } from '@aerovec/core';
import type { ScenarioRuntimeMeta } from '../scenarios/assetCatalog.js';
import {
  fidelityFromCode,
  modeFromCode,
  TF_CUSTOM_FCS_ACTIVE,
  TF_F_AB_MASK,
  TF_F_AGL,
  TF_F_AIRSPEED,
  TF_F_ALPHA,
  TF_F_ALT,
  TF_F_BETA,
  TF_F_FIDELITY,
  TF_F_FUEL,
  TF_F_FUEL_MAX,
  TF_F_GEAR_CONTACT,
  TF_F_GEAR_DEPLOYED,
  TF_F_GROSS_THRUST,
  TF_F_MACH,
  TF_F_MODE,
  TF_F_NOZZLE_0,
  TF_F_NOZZLE_1,
  TF_F_NOZZLE_2,
  TF_F_NOZZLE_3,
  TF_F_NOZZLE_COUNT,
  TF_F_NZ,
  TF_F_Q0,
  TF_F_Q1,
  TF_F_Q2,
  TF_F_Q3,
  TF_F_QBAR,
  TF_F_STORES_MASK,
  TF_F_THROTTLE,
  TF_F_VEL_D,
  TF_L_WEIGHT,
  TF_PHYS_MS_PER_SIM_SEC,
  TF_PROTECTIVE_SLOWMO,
  TF_SIM_SPEED_RATIO,
  TF_TIME_SEC,
  TF_VEHICLE_COUNT,
  TF_VEHICLES_OFFSET,
  V_FLAG_BURNING,
  V_FLAG_CPA_REACHED,
  V_FLAG_GUIDANCE,
  V_FLAG_MOUNTED,
  V_FLAG_ON_RAIL,
  V_OFF_BEST_CPA,
  V_OFF_FLAGS,
  V_OFF_MACH,
  V_OFF_RANGE,
  VEHICLE_BLOCK_STRIDE
} from '../worker/simProtocol.js';

const RAD2DEG = 180 / Math.PI;

export interface FidelityBadgeStyle {
  readonly labelZh: string;
  readonly labelEn: string;
  readonly bg: string;
  readonly border: string;
  readonly text: string;
}

export function getFidelityBadgeStyle(tag: FidelityTag): FidelityBadgeStyle {
  switch (tag) {
    case 'wind_tunnel':
      return {
        labelZh: '风洞真值',
        labelEn: 'WIND TUNNEL',
        bg: 'rgba(6, 78, 59, 0.78)',
        border: '#10b981',
        text: '#a7f3d0'
      };
    case 'synthetic_extension':
      return {
        labelZh: '合成数据',
        labelEn: 'SYNTHETIC',
        bg: 'rgba(146, 64, 14, 0.88)',
        border: '#f59e0b',
        text: '#fef3c7'
      };
    case 'illustrative':
      return {
        labelZh: '示意模型',
        labelEn: 'ILLUSTRATIVE',
        bg: 'rgba(107, 33, 168, 0.86)',
        border: '#c084fc',
        text: '#f3e8ff'
      };
    case 'parametric_open':
      return {
        labelZh: '公开参数',
        labelEn: 'PARAMETRIC',
        bg: 'rgba(12, 74, 110, 0.82)',
        border: '#38bdf8',
        text: '#e0f2fe'
      };
    default:
      return {
        labelZh: '占位数据',
        labelEn: 'PLACEHOLDER',
        bg: 'rgba(71, 85, 105, 0.8)',
        border: '#94a3b8',
        text: '#f1f5f9'
      };
  }
}

/**
 * 原生 Canvas 2D 高频平显 HUD（严格绕过 React 60Hz 状态重渲染）。
 */
export class HudCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private width = 1280;
  private height = 720;
  private dpr = 1;
  private visible = true;
  private touchControlsActive = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const context = canvas.getContext('2d');
    if (!context) {
      throw new Error('Failed to initialize 2D context for HudCanvas');
    }
    this.ctx = context;
    this.resize(canvas.clientWidth || 1280, canvas.clientHeight || 720);
  }

  public setVisible(visible: boolean): void {
    this.visible = visible;
    if (!visible) {
      this.ctx.clearRect(0, 0, this.width, this.height);
    }
  }

  public setTouchControlsActive(active: boolean): void {
    this.touchControlsActive = active;
  }

  public resize(cssWidth: number, cssHeight: number): void {
    if (cssWidth <= 0 || cssHeight <= 0) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = cssWidth;
    this.height = cssHeight;
    this.canvas.width = Math.round(cssWidth * this.dpr);
    this.canvas.height = Math.round(cssHeight * this.dpr);
  }

  public render(frame: Float64Array | null, meta: ScenarioRuntimeMeta | null): void {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    if (!this.visible || !frame) return;

    const W = this.width;
    const H = this.height;
    const compact = H < 460 || W < 820;
    const cx = W * 0.5;
    const cy = H * 0.5;

    // 标量在前 FRD->NED 四元数转欧拉角 (phi, theta, psi)
    const q0 = frame[TF_F_Q0]!;
    const q1 = frame[TF_F_Q1]!;
    const q2 = frame[TF_F_Q2]!;
    const q3 = frame[TF_F_Q3]!;
    const phi = Math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2));
    const sinTheta = Math.max(-1, Math.min(1, 2 * (q0 * q2 - q3 * q1)));
    const theta = Math.asin(sinTheta);
    let psi = Math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3));
    if (psi < 0) psi += Math.PI * 2;

    const airspeed = frame[TF_F_AIRSPEED]!;
    const mach = frame[TF_F_MACH]!;
    const altM = frame[TF_F_ALT]!;
    const aglM = frame[TF_F_AGL]!;
    const alphaDeg = frame[TF_F_ALPHA]! * RAD2DEG;
    const betaDeg = frame[TF_F_BETA]! * RAD2DEG;
    const nzG = frame[TF_F_NZ]!;
    const qbarKpa = frame[TF_F_QBAR]! / 1000;
    const vsiMS = -frame[TF_F_VEL_D]!;
    const throttle = frame[TF_F_THROTTLE]!;
    const abLit = Math.round(frame[TF_F_AB_MASK]!) !== 0;
    const thrustKn = frame[TF_F_GROSS_THRUST]! / 1000;
    const fuelKg = frame[TF_F_FUEL]!;
    const fuelMaxKg = Math.max(1, frame[TF_F_FUEL_MAX]!);
    const fidelity = fidelityFromCode(frame[TF_F_FIDELITY]!);
    const mode = modeFromCode(frame[TF_F_MODE]!);
    const tableWeight = frame[TF_L_WEIGHT]!;

    const hudGreen = '#38f59a';
    const hudDim = 'rgba(56, 245, 154, 0.45)';

    ctx.save();
    ctx.strokeStyle = hudGreen;
    ctx.fillStyle = hudGreen;
    ctx.lineWidth = compact ? 1.25 : 1.6;

    // ==================== 1. 中央人工地平线与俯仰梯 ====================
    const ladderR = Math.min(W * 0.2, H * (compact ? 0.28 : 0.29));
    const pxPerDeg = ladderR / 18;

    ctx.save();
    ctx.beginPath();
    ctx.rect(cx - ladderR * 1.15, cy - ladderR * 0.95, ladderR * 2.3, ladderR * 1.9);
    ctx.clip();

    ctx.translate(cx, cy);
    ctx.rotate(-phi);

    const thetaDeg = theta * RAD2DEG;
    const minPitch = Math.floor((thetaDeg - 25) / 5) * 5;
    const maxPitch = Math.ceil((thetaDeg + 25) / 5) * 5;

    ctx.font = compact ? '600 10px ui-monospace, monospace' : '600 11px ui-monospace, monospace';
    ctx.textBaseline = 'middle';

    for (let deg = minPitch; deg <= maxPitch; deg += 5) {
      if (deg < -90 || deg > 90) continue;
      const y = (thetaDeg - deg) * pxPerDeg;
      if (deg === 0) {
        ctx.save();
        ctx.lineWidth = compact ? 1.5 : 2;
        ctx.beginPath();
        ctx.moveTo(-ladderR * 1.05, y);
        ctx.lineTo(-24, y);
        ctx.moveTo(24, y);
        ctx.lineTo(ladderR * 1.05, y);
        ctx.stroke();
        ctx.restore();
      } else {
        const halfW = compact ? 42 : 56;
        const gap = 22;
        const tickDir = deg > 0 ? 6 : -6;
        ctx.save();
        if (deg < 0) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(-halfW, y + tickDir);
        ctx.lineTo(-halfW, y);
        ctx.lineTo(-gap, y);
        ctx.moveTo(gap, y);
        ctx.lineTo(halfW, y);
        ctx.lineTo(halfW, y + tickDir);
        ctx.stroke();
        ctx.restore();

        const label = `${Math.abs(deg)}`;
        ctx.textAlign = 'right';
        ctx.fillText(label, -halfW - 5, y);
        ctx.textAlign = 'left';
        ctx.fillText(label, halfW + 5, y);
      }
    }
    ctx.restore();

    // 机头水线基准 (-W-)
    ctx.beginPath();
    ctx.moveTo(cx - 18, cy);
    ctx.lineTo(cx - 7, cy);
    ctx.lineTo(cx - 3.5, cy + 5);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + 3.5, cy + 5);
    ctx.lineTo(cx + 7, cy);
    ctx.lineTo(cx + 18, cy);
    ctx.stroke();

    // 速度矢量标记（FPM）
    const fpmX = cx + Math.max(-ladderR * 0.9, Math.min(ladderR * 0.9, betaDeg * pxPerDeg * 0.85));
    const fpmY = cy + Math.max(-ladderR * 0.85, Math.min(ladderR * 0.85, alphaDeg * pxPerDeg * 0.85));
    ctx.beginPath();
    ctx.arc(fpmX, fpmY, 6, 0, Math.PI * 2);
    ctx.moveTo(fpmX - 15, fpmY);
    ctx.lineTo(fpmX - 6, fpmY);
    ctx.moveTo(fpmX + 6, fpmY);
    ctx.lineTo(fpmX + 15, fpmY);
    ctx.moveTo(fpmX, fpmY - 6);
    ctx.lineTo(fpmX, fpmY - 12);
    ctx.stroke();

    // ==================== 2. 顶部航向带与保真度徽标 ====================
    const topTapeY = compact ? 52 : 66;
    const hdgW = compact ? 190 : 250;
    const hdgDeg = psi * RAD2DEG;
    ctx.save();
    ctx.strokeStyle = hudDim;
    ctx.beginPath();
    ctx.moveTo(cx - hdgW * 0.5, topTapeY);
    ctx.lineTo(cx + hdgW * 0.5, topTapeY);
    ctx.stroke();

    ctx.strokeStyle = hudGreen;
    ctx.font = compact ? '600 10px ui-monospace, monospace' : '600 11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    const pxPerHdgDeg = hdgW / 50;
    const baseHdg = Math.floor(hdgDeg / 5) * 5;
    for (let d = baseHdg - 25; d <= baseHdg + 25; d += 5) {
      const x = cx + (d - hdgDeg) * pxPerHdgDeg;
      if (x < cx - hdgW * 0.5 || x > cx + hdgW * 0.5) continue;
      const major = ((d % 10) + 10) % 10 === 0;
      ctx.beginPath();
      ctx.moveTo(x, topTapeY);
      ctx.lineTo(x, topTapeY - (major ? 8 : 4));
      ctx.stroke();
      if (major) {
        const norm = (((d % 360) + 360) % 360) / 10;
        const lbl =
          norm === 0 ? 'N' : norm === 9 ? 'E' : norm === 18 ? 'S' : norm === 27 ? 'W' : String(norm).padStart(2, '0');
        ctx.fillText(lbl, x, topTapeY - 12);
      }
    }
    // 当前航向数字框
    ctx.fillStyle = 'rgba(5, 16, 26, 0.78)';
    ctx.fillRect(cx - 24, topTapeY + 4, 48, 18);
    ctx.strokeRect(cx - 24, topTapeY + 4, 48, 18);
    ctx.fillStyle = hudGreen;
    ctx.fillText(String(Math.round(hdgDeg) % 360).padStart(3, '0'), cx, topTapeY + 16);
    ctx.restore();

    // 显著保真度徽标（synthetic_extension / illustrative 高对比展示）
    this.drawFidelityBanner(ctx, cx, topTapeY + 30, fidelity, tableWeight, frame, compact);

    // ==================== 3. 左侧空速 / 马赫 / 迎角 / 过载读数 ====================
    const leftX = compact ? Math.max(16, cx - ladderR - 95) : Math.max(28, cx - ladderR - 135);
    const tapeH = compact ? 130 : 185;
    const boxW = compact ? 74 : 88;
    ctx.save();
    ctx.fillStyle = 'rgba(4, 15, 24, 0.65)';
    ctx.fillRect(leftX, cy - 16, boxW, 32);
    ctx.strokeRect(leftX, cy - 16, boxW, 32);
    ctx.font = compact ? '700 13px ui-monospace, monospace' : '700 15px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = hudGreen;
    ctx.fillText(`${Math.round(airspeed)}`, leftX + boxW - 22, cy + 4);
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.fillText('m/s', leftX + boxW - 4, cy + 4);

    // 左下方核心气动数据块
    ctx.textAlign = 'left';
    const infoFont = compact ? '600 11px ui-monospace, monospace' : '600 12px ui-monospace, monospace';
    ctx.font = infoFont;
    const lh = compact ? 15 : 18;
    const leftInfoY = cy + 28;
    ctx.fillText(`M  ${mach.toFixed(2)}`, leftX, leftInfoY);
    ctx.fillText(`α  ${alphaDeg.toFixed(1)}°`, leftX, leftInfoY + lh);
    ctx.fillText(`β  ${betaDeg.toFixed(1)}°`, leftX, leftInfoY + lh * 2);
    ctx.fillText(`Nz ${nzG.toFixed(2)} G`, leftX, leftInfoY + lh * 3);
    ctx.fillText(`q̄  ${qbarKpa.toFixed(1)} kPa`, leftX, leftInfoY + lh * 4);
    ctx.fillStyle = '#93c5fd';
    ctx.fillText(`FCS ${mode.toUpperCase()}`, leftX, cy - 26);

    // 空速标尺竖线
    ctx.strokeStyle = hudDim;
    ctx.beginPath();
    ctx.moveTo(leftX + boxW + 6, cy - tapeH * 0.5);
    ctx.lineTo(leftX + boxW + 6, cy + tapeH * 0.5);
    ctx.stroke();
    ctx.restore();

    // ==================== 4. 右侧高度 / AGL / 升降率 / 起落架 ====================
    const rightX = compact ? Math.min(W - boxW - 16, cx + ladderR + 22) : Math.min(W - boxW - 28, cx + ladderR + 48);
    ctx.save();
    ctx.fillStyle = 'rgba(4, 15, 24, 0.65)';
    ctx.fillRect(rightX, cy - 16, boxW, 32);
    ctx.strokeRect(rightX, cy - 16, boxW, 32);
    ctx.font = compact ? '700 13px ui-monospace, monospace' : '700 15px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = hudGreen;
    ctx.fillText(`${Math.round(altM)}`, rightX + boxW - 16, cy + 4);
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.fillText('m', rightX + boxW - 4, cy + 4);

    ctx.textAlign = 'left';
    ctx.font = infoFont;
    const rightInfoY = cy + 28;
    ctx.fillText(`AGL ${Math.round(aglM)} m`, rightX, rightInfoY);
    ctx.fillText(`VSI ${vsiMS >= 0 ? '+' : ''}${vsiMS.toFixed(1)}`, rightX, rightInfoY + lh);
    const gearDn = frame[TF_F_GEAR_DEPLOYED]! > 0.5;
    const wow = Math.round(frame[TF_F_GEAR_CONTACT]!) > 0;
    ctx.fillStyle = wow ? '#fbbf24' : gearDn ? '#38bdf8' : hudDim;
    ctx.fillText(wow ? 'WOW CONTACT' : gearDn ? 'GEAR DOWN' : 'GEAR UP', rightX, rightInfoY + lh * 2);

    ctx.fillStyle = hudGreen;
    ctx.fillText(`T  ${frame[TF_TIME_SEC]!.toFixed(1)} s`, rightX, cy - 26);

    ctx.strokeStyle = hudDim;
    ctx.beginPath();
    ctx.moveTo(rightX - 6, cy - tapeH * 0.5);
    ctx.lineTo(rightX - 6, cy + tapeH * 0.5);
    ctx.stroke();
    ctx.restore();

    // ==================== 5 & 6. 底部 TVC 与挂弹卡片（触控双摇杆开启时自动避让零重叠） ====================
    const tvcW = compact ? 182 : 216;
    const storesW = compact ? 162 : 192;
    let botY = H - (compact ? 64 : 84);
    let tvcX = compact ? 14 : 24;
    let storesX = W - storesW - (compact ? 14 : 24);

    if (this.touchControlsActive) {
      const joySafe = compact ? 136 : 168;
      if (W - joySafe * 2 >= tvcW + storesW + 14) {
        // 横屏宽裕空间：向内收进双摇杆之间的底部安全带，零遮挡
        tvcX = joySafe;
        storesX = W - joySafe - storesW;
        this.drawTvcAndPropulsionWidget(
          ctx,
          tvcX,
          botY,
          frame,
          meta,
          throttle,
          abLit,
          thrustKn,
          fuelKg,
          fuelMaxKg,
          compact
        );
        this.drawStoresWidget(ctx, storesX, botY, frame, meta, compact);
      }
      // 窄分栏（手机横屏同时展开右侧工作台时）省略底部大卡片，防止与空速/高度框或双摇杆重叠
    } else {
      this.drawTvcAndPropulsionWidget(
        ctx,
        tvcX,
        botY,
        frame,
        meta,
        throttle,
        abLit,
        thrustKn,
        fuelKg,
        fuelMaxKg,
        compact
      );
      this.drawStoresWidget(ctx, storesX, botY, frame, meta, compact);
    }

    ctx.restore();
  }

  private drawFidelityBanner(
    ctx: CanvasRenderingContext2D,
    cx: number,
    y: number,
    fidelity: FidelityTag,
    tableWeight: number,
    frame: Float64Array,
    compact: boolean
  ): void {
    const style = getFidelityBadgeStyle(fidelity);
    const isWarn = fidelity === 'synthetic_extension' || fidelity === 'illustrative';
    const text = `${style.labelZh} / ${style.labelEn}  (w=${tableWeight.toFixed(2)})`;

    ctx.save();
    ctx.font = compact ? '700 10px ui-sans-serif, system-ui, sans-serif' : '700 11px ui-sans-serif, system-ui, sans-serif';
    const tw = ctx.measureText(text).width;
    const padX = isWarn ? 12 : 9;
    const boxH = compact ? 20 : 23;
    const boxW = tw + padX * 2;

    ctx.fillStyle = style.bg;
    ctx.strokeStyle = style.border;
    ctx.lineWidth = isWarn ? 2 : 1.2;
    ctx.beginPath();
    ctx.roundRect(cx - boxW * 0.5, y, boxW, boxH, 5);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = style.text;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, cx, y + boxH * 0.5 + 0.5);

    // 保护性慢放或自定义飞控状态副徽标
    const slowMo = frame[TF_PROTECTIVE_SLOWMO]! > 0.5;
    const customFcs = frame[TF_CUSTOM_FCS_ACTIVE]! > 0.5;
    if (slowMo || customFcs) {
      const subParts: string[] = [];
      if (customFcs) subParts.push('CUSTOM FCS ACTIVE');
      if (slowMo) subParts.push(`保护性慢放 ${(frame[TF_SIM_SPEED_RATIO]! * 100).toFixed(0)}%`);
      const subText = subParts.join(' · ');
      const subY = y + boxH + 4;
      ctx.font = '600 10px ui-monospace, monospace';
      const sw = ctx.measureText(subText).width + 14;
      ctx.fillStyle = slowMo ? 'rgba(185, 28, 28, 0.85)' : 'rgba(14, 116, 144, 0.82)';
      ctx.strokeStyle = slowMo ? '#f87171' : '#22d3ee';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(cx - sw * 0.5, subY, sw, 17, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(subText, cx, subY + 9);
    }
    ctx.restore();
  }

  private drawTvcAndPropulsionWidget(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    frame: Float64Array,
    meta: ScenarioRuntimeMeta | null,
    throttle: number,
    abLit: boolean,
    thrustKn: number,
    fuelKg: number,
    fuelMaxKg: number,
    compact: boolean
  ): void {
    const w = compact ? 182 : 216;
    const h = compact ? 52 : 66;
    ctx.save();
    ctx.fillStyle = 'rgba(4, 14, 24, 0.72)';
    ctx.strokeStyle = 'rgba(56, 245, 154, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 6);
    ctx.fill();
    ctx.stroke();

    // TVC 偏转十字仪
    const r = compact ? 16 : 20;
    const rcx = x + r + 10;
    const rcy = y + h * 0.5;
    ctx.strokeStyle = 'rgba(56, 245, 154, 0.4)';
    ctx.beginPath();
    ctx.arc(rcx, rcy, r, 0, Math.PI * 2);
    ctx.moveTo(rcx - r, rcy);
    ctx.lineTo(rcx + r, rcy);
    ctx.moveTo(rcx, rcy - r);
    ctx.lineTo(rcx, rcy + r);
    ctx.stroke();

    const nCount = Math.round(frame[TF_F_NOZZLE_COUNT]!);
    const n0Deg = frame[TF_F_NOZZLE_0]! * RAD2DEG;
    const n1Deg = frame[TF_F_NOZZLE_1]! * RAD2DEG;
    const n2Deg = frame[TF_F_NOZZLE_2]! * RAD2DEG;
    const n3Deg = frame[TF_F_NOZZLE_3]! * RAD2DEG;

    let dotX = 0;
    let dotY = 0;
    let tvcText = 'TVC 0.0°';
    if (meta?.airframeKind === 'su35' && nCount >= 2) {
      // Su-35 双喷口外倾 32° 合成矢量方向指示
      dotY = -((n0Deg + n1Deg) * 0.5) / 18;
      dotX = ((n0Deg - n1Deg) * 0.5) / 18;
      tvcText = `TVC L${n0Deg.toFixed(1)}° R${n1Deg.toFixed(1)}°`;
    } else if (meta?.airframeKind === 'fa18_harv' && nCount >= 4) {
      dotY = -((n0Deg + n2Deg) * 0.5) / 22;
      dotX = ((n1Deg + n3Deg) * 0.5) / 22;
      tvcText = `TVCS P${((n0Deg + n2Deg) * 0.5).toFixed(1)}° Y${((n1Deg + n3Deg) * 0.5).toFixed(1)}°`;
    } else {
      dotY = -n0Deg / 20;
      dotX = n1Deg / 20;
      tvcText = `AVEN P${n0Deg.toFixed(1)}° Y${n1Deg.toFixed(1)}°`;
    }
    const clampedX = Math.max(-1, Math.min(1, dotX)) * (r - 3);
    const clampedY = Math.max(-1, Math.min(1, dotY)) * (r - 3);
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.arc(rcx + clampedX, rcy + clampedY, 3.5, 0, Math.PI * 2);
    ctx.fill();

    // 右侧文字与燃油条
    const tx = rcx + r + 10;
    ctx.font = compact ? '600 9.5px ui-monospace, monospace' : '600 10.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#38f59a';
    ctx.fillText(tvcText, tx, y + (compact ? 14 : 17));
    ctx.fillStyle = abLit ? '#fb923c' : '#a7f3d0';
    ctx.fillText(
      `PLA ${(throttle * 100).toFixed(0)}% ${abLit ? 'A/B' : 'MIL'} ${thrustKn.toFixed(0)}kN`,
      tx,
      y + (compact ? 28 : 34)
    );

    const fuelFrac = Math.max(0, Math.min(1, fuelKg / fuelMaxKg));
    const barW = w - (tx - x) - 10;
    const barY = y + (compact ? 37 : 46);
    ctx.fillStyle = 'rgba(30, 41, 59, 0.85)';
    ctx.fillRect(tx, barY, barW, 6);
    ctx.fillStyle = fuelFrac < 0.2 ? '#ef4444' : '#38bdf8';
    ctx.fillRect(tx, barY, barW * fuelFrac, 6);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.fillText(
      `FUEL ${Math.round(fuelKg)}kg · ${frame[TF_PHYS_MS_PER_SIM_SEC]!.toFixed(0)}ms/s`,
      tx,
      barY + (compact ? 14 : 15)
    );

    ctx.restore();
  }

  private drawStoresWidget(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    frame: Float64Array,
    meta: ScenarioRuntimeMeta | null,
    compact: boolean
  ): void {
    const w = compact ? 162 : 192;
    const h = compact ? 52 : 66;
    const vCount = Math.round(frame[TF_VEHICLE_COUNT]!);
    const storesMask = Math.round(frame[TF_F_STORES_MASK]!);

    ctx.save();
    ctx.fillStyle = 'rgba(4, 14, 24, 0.72)';
    ctx.strokeStyle = 'rgba(56, 245, 154, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 6);
    ctx.fill();
    ctx.stroke();

    ctx.font = compact ? '700 9.5px ui-monospace, monospace' : '700 10.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#38f59a';
    ctx.fillText(`STORES / TEST VEHICLES (${vCount})`, x + 8, y + (compact ? 14 : 16));

    if (vCount === 0) {
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText('洁净气动构型（无外挂）', x + 8, y + (compact ? 33 : 38));
      ctx.restore();
      return;
    }

    ctx.font = compact ? '600 9.5px ui-monospace, monospace' : '600 10px ui-monospace, monospace';
    const rowStep = compact ? 16 : 20;
    for (let i = 0; i < Math.min(vCount, 2); i++) {
      const base = TF_VEHICLES_OFFSET + i * VEHICLE_BLOCK_STRIDE;
      const flags = Math.round(frame[base + V_OFF_FLAGS]!);
      const mounted = (flags & V_FLAG_MOUNTED) !== 0;
      const onRail = (flags & V_FLAG_ON_RAIL) !== 0;
      const burning = (flags & V_FLAG_BURNING) !== 0;
      const guid = (flags & V_FLAG_GUIDANCE) !== 0;
      const cpa = (flags & V_FLAG_CPA_REACHED) !== 0;
      const mach = frame[base + V_OFF_MACH]!;
      const rng = frame[base + V_OFF_RANGE]!;
      const bestCpa = frame[base + V_OFF_BEST_CPA]!;
      const label = meta?.vehicleIds[i] ?? `V${i + 1}`;
      const rowY = y + (compact ? 30 : 35) + i * rowStep;

      if (mounted) {
        const attachedBit = (storesMask & (1 << i)) !== 0;
        ctx.fillStyle = attachedBit ? '#a7f3d0' : '#94a3b8';
        ctx.fillText(`${label}: READY [MOUNTED]`, x + 8, rowY);
      } else if (cpa) {
        ctx.fillStyle = '#34d399';
        ctx.fillText(`${label}: CPA ${bestCpa >= 0 ? bestCpa.toFixed(1) : '--'}m`, x + 8, rowY);
      } else {
        ctx.fillStyle = burning ? '#fbbf24' : '#38bdf8';
        const st = onRail ? 'RAIL' : burning ? 'BURN' : guid ? 'GLIDE' : 'FREE';
        const rngStr = rng >= 0 ? `${(rng / 1000).toFixed(2)}km` : '--';
        ctx.fillText(`${label}: ${st} M${mach.toFixed(2)} ${rngStr}`, x + 8, rowY);
      }
    }

    ctx.restore();
  }
}
