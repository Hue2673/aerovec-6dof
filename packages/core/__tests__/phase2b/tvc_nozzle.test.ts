import { describe, expect, it } from 'vitest';
import {
  analyzeControlEffectiveness,
  createCantedDualNozzleConfigs,
  createTvcNozzleEvaluation,
  createVec3,
  linearizeSystem,
  TvcNozzle,
  vec3Cross,
  vec3Sub
} from '../../src/index.js';

const DEG = Math.PI / 180;

describe('Phase 2b: TvcNozzle generic multi-axis & canted 32° dual nozzle', () => {
  it('matches hand-calculated dynamic lever-arm moment (r_hinge - r_cg) × F_vec within < 1e-12', () => {
    const nozzle = new TvcNozzle({
      id: 'axisymmetric_3d',
      hingePoint: [-6.45, 0.15, 0.08],
      thrustLineAngles: { pitchRad: 1.5 * DEG, yawRad: -0.5 * DEG },
      nozzleAxes: [
        {
          name: 'pitch',
          axis: [0, 1, 0],
          minRad: -20 * DEG,
          maxRad: 20 * DEG,
          maxRateRadPerSec: 60 * DEG,
          tauSec: 0.05
        },
        {
          name: 'yaw',
          axis: [0, 0, 1],
          minRad: -20 * DEG,
          maxRad: 20 * DEG,
          maxRateRadPerSec: 60 * DEG,
          tauSec: 0.05
        }
      ],
      coneLimitRad: 20 * DEG,
      kLoss: 0.08
    });

    const grossThrust = 128_500;
    const angles = new Float64Array([11.5 * DEG, -7.2 * DEG]);
    const evalOut = createTvcNozzleEvaluation();

    // 测试燃耗过程中瞬时质心 r_cg 动态移动的多个工况
    const cgSamples: ReadonlyArray<readonly [number, number, number]> = [
      [0.0, 0.0, 0.0],
      [0.42, -0.03, 0.05],
      [-0.35, 0.02, -0.04]
    ];

    const arm = createVec3();
    const expectedMoment = createVec3();
    let maxRelErr = 0;

    for (const [cx, cy, cz] of cgSamples) {
      const cg = createVec3(cx, cy, cz);
      nozzle.evaluateInPlace(grossThrust, angles, cg, evalOut);

      // 校验偏转损耗与单位矢量长度
      const dirNorm = Math.hypot(
        evalOut.thrustDirectionBody[0]!,
        evalOut.thrustDirectionBody[1]!,
        evalOut.thrustDirectionBody[2]!
      );
      expect(Math.abs(dirNorm - 1)).toBeLessThan(1e-15);

      const expectedEff = grossThrust * (1 - 0.08 * Math.sin(evalOut.totalDeflectionRad) ** 2);
      expect(Math.abs(evalOut.effectiveThrustN - expectedEff) / expectedEff).toBeLessThan(1e-15);

      vec3Sub(arm, nozzle.hingePoint, cg);
      vec3Cross(expectedMoment, arm, evalOut.forceBodyN);

      const errNorm = Math.hypot(
        evalOut.momentCgNm[0]! - expectedMoment[0]!,
        evalOut.momentCgNm[1]! - expectedMoment[1]!,
        evalOut.momentCgNm[2]! - expectedMoment[2]!
      );
      const refNorm = Math.hypot(expectedMoment[0]!, expectedMoment[1]!, expectedMoment[2]!);
      const relErr = errNorm / refNorm;
      if (relErr > maxRelErr) maxRelErr = relErr;
      expect(relErr).toBeLessThan(1e-12);
    }

    // 同时验证 3D 圆锥角限幅：18° + 18° 合成超过 20° 圆锥，被精确截断至 20°
    const overAngles = new Float64Array([18 * DEG, 18 * DEG]);
    nozzle.evaluateInPlace(grossThrust, overAngles, createVec3(0, 0, 0), evalOut);
    expect(evalOut.coneLimited).toBe(true);
    expect(Math.abs(evalOut.totalDeflectionRad - 20 * DEG)).toBeLessThan(1e-14);
    expect(maxRelErr).toBeLessThan(1e-12);
  });

  it('dual canted 32° single-plane nozzles: rank === 2, symmetric -> pure pitch, differential M_z/M_x matches analytical geometry (< 1e-9)', () => {
    const cantRad = 32 * DEG;
    const hingeXM = -6.8;
    const halfSpanYM = 0.78;
    const thrustPerEngine = 142_000;

    // 测试两种垂向布局：dz === 0 与 dz !== 0
    const layouts = [
      { name: 'in-plane (dz=0)', hingeZM: 0.0, cg: createVec3(0.25, 0, 0.0) },
      { name: 'vertical-offset (dz!=0)', hingeZM: 0.18, cg: createVec3(0.35, 0, -0.06) }
    ];

    for (const layout of layouts) {
      const pair = createCantedDualNozzleConfigs({
        idPrefix: 'al41f1s_test',
        hingeXM,
        halfSpanYM,
        hingeZM: layout.hingeZM,
        cantAngleRad: cantRad,
        minRad: -15 * DEG,
        maxRad: 15 * DEG,
        maxRateRadPerSec: 60 * DEG,
        tauSec: 0.05,
        kLoss: 0.06
      });
      const left = new TvcNozzle(pair.left);
      const right = new TvcNozzle(pair.right);
      const evalL = createTvcNozzleEvaluation();
      const evalR = createTvcNozzleEvaluation();
      const aL = new Float64Array(1);
      const aR = new Float64Array(1);

      const dx = hingeXM - layout.cg[0]!; // < 0
      const dz = layout.hingeZM - layout.cg[2]!;

      // 1. 线性化求 3x2 控制效能矩阵 B = d[Mx, My, Mz] / d[deltaL, deltaR]，验证数值秩严格为 2
      const lin = linearizeSystem(
        (_x, u, outM) => {
          aL[0] = u[0]!;
          aR[0] = u[1]!;
          left.evaluateInPlace(thrustPerEngine, aL, layout.cg, evalL);
          right.evaluateInPlace(thrustPerEngine, aR, layout.cg, evalR);
          outM[0] = evalL.momentCgNm[0]! + evalR.momentCgNm[0]!;
          outM[1] = evalL.momentCgNm[1]! + evalR.momentCgNm[1]!;
          outM[2] = evalL.momentCgNm[2]! + evalR.momentCgNm[2]!;
        },
        {
          xTrim: new Float64Array(3),
          uTrim: new Float64Array([0, 0]),
          stateNames: ['Mx', 'My', 'Mz'],
          inputNames: ['deltaL', 'deltaR'],
          inputSteps: [1e-5, 1e-5]
        }
      );

      const eff = analyzeControlEffectiveness(lin.B, 3, 2, 1e-9);
      expect(eff.rank).toBe(2);
      expect(eff.singularValues[0]!).toBeGreaterThan(1e5);
      expect(eff.singularValues[1]!).toBeGreaterThan(1e5);

      // 同时扩展为 3 列（左、右、对称指令线性组合）验证列空间维度仍严格为 2（绝无第 3 轴独立自由度）
      const B3 = new Float64Array(9);
      for (let r = 0; r < 3; r++) {
        B3[r * 3 + 0] = lin.B[r * 2 + 0]!;
        B3[r * 3 + 1] = lin.B[r * 2 + 1]!;
        B3[r * 3 + 2] = 0.5 * (lin.B[r * 2 + 0]! + lin.B[r * 2 + 1]!);
      }
      const eff3 = analyzeControlEffectiveness(B3, 3, 3, 1e-9);
      expect(eff3.rank).toBe(2);

      // 2. 对称偏转 (deltaL === deltaR)：严格仅产生纯俯仰，Mx === 0 且 Mz === 0
      for (const deg of [-12, -5, 7.5, 14]) {
        const d = deg * DEG;
        aL[0] = d;
        aR[0] = d;
        left.evaluateInPlace(thrustPerEngine, aL, layout.cg, evalL);
        right.evaluateInPlace(thrustPerEngine, aR, layout.cg, evalR);

        const mx = evalL.momentCgNm[0]! + evalR.momentCgNm[0]!;
        const my = evalL.momentCgNm[1]! + evalR.momentCgNm[1]!;
        const mz = evalL.momentCgNm[2]! + evalR.momentCgNm[2]!;

        expect(Math.abs(mx)).toBeLessThan(1e-9);
        expect(Math.abs(mz)).toBeLessThan(1e-9);

        const fEff = thrustPerEngine * (1 - 0.06 * Math.sin(d) ** 2);
        const expectedMy = 2 * fEff * (dz * Math.cos(d) + dx * Math.cos(cantRad) * Math.sin(d));
        expect(Math.abs(my - expectedMy) / Math.max(1, Math.abs(expectedMy))).toBeLessThan(1e-12);
      }

      // 3. 差动偏转 (deltaL === +d, deltaR === -d)：偏航/滚转比值 Mz/Mx 精确匹配解析几何比值 (< 1e-9)
      const analyticalYawToRollRatio =
        (-dx * Math.sin(cantRad)) / (halfSpanYM * Math.cos(cantRad) + dz * Math.sin(cantRad));

      for (const deg of [2, 8, 15]) {
        const d = deg * DEG;
        aL[0] = d;
        aR[0] = -d;
        left.evaluateInPlace(thrustPerEngine, aL, layout.cg, evalL);
        right.evaluateInPlace(thrustPerEngine, aR, layout.cg, evalR);

        const mx = evalL.momentCgNm[0]! + evalR.momentCgNm[0]!;
        const mz = evalL.momentCgNm[2]! + evalR.momentCgNm[2]!;
        const measuredRatio = mz / mx;
        const relErr = Math.abs(measuredRatio - analyticalYawToRollRatio) / Math.abs(analyticalYawToRollRatio);
        expect(relErr).toBeLessThan(1e-9);
      }

      // 线性化差动列 (B[:,0] - B[:,1]) 的 Mz/Mx 比值同样精确匹配解析几何比值
      const diffMx = lin.B[0 * 2 + 0]! - lin.B[0 * 2 + 1]!;
      const diffMy = lin.B[1 * 2 + 0]! - lin.B[1 * 2 + 1]!;
      const diffMz = lin.B[2 * 2 + 0]! - lin.B[2 * 2 + 1]!;
      expect(Math.abs(diffMy)).toBeLessThan(1e-6);
      expect(
        Math.abs(diffMz / diffMx - analyticalYawToRollRatio) / Math.abs(analyticalYawToRollRatio)
      ).toBeLessThan(1e-9);
    }
  });

  it('enforces continuous (tau >= 4*dt) vs exact exponential discrete (tau < 4*dt) actuator gating', () => {
    const dt = 0.005; // 200 Hz
    const nozzle = new TvcNozzle({
      id: 'mixed_tau_nozzle',
      hingePoint: [-5, 0, 0],
      nozzleAxes: [
        {
          name: 'slow_continuous',
          axis: [0, 1, 0],
          minRad: -0.35,
          maxRad: 0.35,
          maxRateRadPerSec: 1.5,
          tauSec: 0.05 // 10 * dt -> continuous safe
        },
        {
          name: 'fast_discrete',
          axis: [0, 0, 1],
          minRad: -0.35,
          maxRad: 0.35,
          maxRateRadPerSec: 100.0,
          tauSec: 0.004 // 0.8 * dt < 4 * dt -> exact discrete exponential
        }
      ],
      kLoss: 0.05
    });

    expect(nozzle.isAxisContinuousSafe(0, dt)).toBe(true);
    expect(nozzle.isAxisContinuousSafe(1, dt)).toBe(false);

    const angles = new Float64Array([0, 0]);
    const cmd = new Float64Array([0.2, 0.2]);
    const derivs = new Float64Array(2);

    nozzle.computeContinuousActuatorDerivatives(angles, cmd, dt, derivs);
    // 轴 0 满足速率限幅 clamp(0.2/0.05 = 4, 1.5) = 1.5
    expect(derivs[0]).toBeCloseTo(1.5, 12);
    // 轴 1 为快轴，RK4 导数为 0，改由步末解析指数更新
    expect(derivs[1]).toBe(0);

    // 推进 1 步验证解析指数离散更新值精确等于 cmd * (1 - exp(-dt/tau))
    angles[0] = angles[0]! + derivs[0]! * dt;
    nozzle.finalizeStepActuators(angles, cmd, dt);
    const expectedFast = 0.2 * (1 - Math.exp(-dt / 0.004));
    expect(Math.abs(angles[1]! - expectedFast)).toBeLessThan(1e-15);

    // 连续推进 50 步快轴无振荡且单调收敛至指令
    for (let k = 0; k < 50; k++) {
      nozzle.finalizeStepActuators(angles, cmd, dt);
      expect(angles[1]!).toBeLessThanOrEqual(0.2 + 1e-15);
    }
    expect(Math.abs(angles[1]! - 0.2)).toBeLessThan(1e-12);
  });
});
