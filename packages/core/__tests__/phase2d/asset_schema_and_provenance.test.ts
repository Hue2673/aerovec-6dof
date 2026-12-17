import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  aeroTableAssetSchema,
  airframeAssetSchema,
  buildAirframeAeroEngine,
  buildAirframeTurbofanUnits,
  buildLandingGearFromAirframe,
  buildMassModelFromAirframe,
  buildVehiclePhysicsComponents,
  createAeroEvalInput,
  createAeroTelemetryLedger,
  engineAssetSchema,
  vehicleAssetSchema
} from '../../src/index.js';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');

function loadJson(relPath: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO_ROOT, relPath), 'utf-8')) as unknown;
}

function sha256File(relPath: string): string {
  const buf = readFileSync(resolve(REPO_ROOT, relPath));
  return createHash('sha256').update(buf).digest('hex');
}

describe('Phase 2d: Full Asset Zod Schema, Provenance Manifest & Sign Conventions', () => {
  it('1. Validates all 14 JSON assets against strict Zod schemas and verifies PROVENANCE_MANIFEST SHA-256', () => {
    const manifest = loadJson('assets/PROVENANCE_MANIFEST.json') as {
      assets: Array<{
        path: string;
        id: string;
        type: string;
        fidelity: string;
        sha256: string;
      }>;
    };

    expect(manifest.assets.length).toBe(14);

    for (const entry of manifest.assets) {
      // 实时 SHA-256 严格匹配清单
      expect(sha256File(entry.path)).toBe(entry.sha256);

      const raw = loadJson(entry.path);
      if (entry.type === 'aerotable') {
        const parsed = aeroTableAssetSchema.parse(raw);
        expect(parsed.id).toBe(entry.id);
        expect(parsed.fidelity).toBe(entry.fidelity);
      } else if (entry.type === 'engine') {
        const parsed = engineAssetSchema.parse(raw);
        expect(parsed.id).toBe(entry.id);
        expect(parsed.fidelity).toBe(entry.fidelity);
      } else if (entry.type === 'airframe') {
        const parsed = airframeAssetSchema.parse(raw);
        expect(parsed.id).toBe(entry.id);
        expect(parsed.fidelity).toBe(entry.fidelity);
        // 同步验证能完整实例化质量与起落架（含 V_max * dt_sub / L < 2 门禁）
        expect(() => buildMassModelFromAirframe(parsed)).not.toThrow();
        expect(() => buildLandingGearFromAirframe(parsed)).not.toThrow();
      } else if (entry.type === 'vehicle') {
        const parsed = vehicleAssetSchema.parse(raw);
        expect(parsed.id).toBe(entry.id);
        expect(parsed.fidelity).toBe(entry.fidelity);
      } else {
        throw new Error(`Unexpected asset type: ${entry.type}`);
      }
    }
  });

  it('2. Enforces anti-fabrication fidelity rules across all aerodynamic tables', () => {
    const f16Sub = aeroTableAssetSchema.parse(loadJson('assets/aerotables/f16_tp1538_subsonic.json'));
    const f16Sup = aeroTableAssetSchema.parse(loadJson('assets/aerotables/f16_synthetic_supersonic.json'));
    const fa18 = aeroTableAssetSchema.parse(loadJson('assets/aerotables/fa18_harv_nasa.json'));
    const su35 = aeroTableAssetSchema.parse(loadJson('assets/aerotables/su35_illustrative.json'));

    // 仅真实 NASA TP-1538 亚声速表标 wind_tunnel，并携带精确源校验和与 [-20°, +90°] 深失速覆盖
    expect(f16Sub.fidelity).toBe('wind_tunnel');
    expect(f16Sub.provenance.sourceSha256).toBe(
      'b9ac8d21cfb749c0e9897766d5f7b3cdcfdafc86ef8e948c064aafdc2e453f07'
    );
    expect(f16Sub.validity.alpha[0]).toBeCloseTo((-20 * Math.PI) / 180, 5);
    expect(f16Sub.validity.alpha[1]).toBeCloseTo((90 * Math.PI) / 180, 5);

    // 合成超声速扩展层显式标注 synthetic_extension
    expect(f16Sup.fidelity).toBe('synthetic_extension');

    // F/A-18 HARV 按批准方案 A 严禁冒充 wind_tunnel，显式标 illustrative 并记录原 MDC 表未公开
    expect(fa18.fidelity).toBe('illustrative');
    expect(fa18.provenance.transcriptionMethod).toContain('proprietary');

    // Su-35 示意资产显式标 illustrative
    expect(su35.fidelity).toBe('illustrative');
  });

  it('3. Verifies physical signConventions and F-16 two-layer interior blend without extrapolation', () => {
    const f16Air = loadJson('assets/airframes/f16_baseline.json');
    const f16Sub = loadJson('assets/aerotables/f16_tp1538_subsonic.json');
    const f16Sup = loadJson('assets/aerotables/f16_synthetic_supersonic.json');
    const fa18Air = loadJson('assets/airframes/fa18_harv_tvc.json');
    const fa18Aero = loadJson('assets/aerotables/fa18_harv_nasa.json');
    const su35Air = loadJson('assets/airframes/su35_illustrative.json');
    const su35Aero = loadJson('assets/aerotables/su35_illustrative.json');

    const engines = [
      { name: 'f16_baseline', eng: buildAirframeAeroEngine(f16Air, f16Sub, f16Sup), mach: 0.45 },
      { name: 'fa18_harv_tvc', eng: buildAirframeAeroEngine(fa18Air, fa18Aero), mach: 0.35 },
      { name: 'su35_illustrative', eng: buildAirframeAeroEngine(su35Air, su35Aero), mach: 0.35 }
    ];

    const inp = createAeroEvalInput();
    const baseL = createAeroTelemetryLedger();
    const pertL = createAeroTelemetryLedger();

    for (const item of engines) {
      inp.airspeedMS = item.mach * 340.294;
      inp.mach = item.mach;
      inp.alphaRad = (5 * Math.PI) / 180;
      inp.betaRad = 0;
      inp.densityKgM3 = 1.225;
      inp.altitudeAglM = 2000;
      inp.deltaERad = 0;
      inp.deltaARad = 0;
      inp.deltaRRad = 0;
      item.eng.evaluate(inp, baseL);

      // deltaE > 0 (后缘下偏) => Cm < 0 (低头)
      inp.deltaERad = (10 * Math.PI) / 180;
      item.eng.evaluate(inp, pertL);
      expect(pertL.totalCoeffs.cm).toBeLessThan(baseL.totalCoeffs.cm);
      inp.deltaERad = 0;

      // deltaA > 0 (右副翼上偏) => Cl > 0 (右滚)
      inp.deltaARad = (10 * Math.PI) / 180;
      item.eng.evaluate(inp, pertL);
      expect(pertL.totalCoeffs.cl).toBeGreaterThan(baseL.totalCoeffs.cl);
      inp.deltaARad = 0;

      // deltaR > 0 (后缘左偏) => Cn < 0 (左偏)
      inp.deltaRRad = (10 * Math.PI) / 180;
      item.eng.evaluate(inp, pertL);
      expect(pertL.totalCoeffs.cn).toBeLessThan(baseL.totalCoeffs.cn);
      inp.deltaRRad = 0;
    }

    // 专项验证 F-16 两层表：亚声速核心区纯 wind_tunnel（零调用合成层），跨声速 0.85 纯 synthetic_extension（零表外外推）
    const f16Engine = engines[0]!.eng;
    inp.mach = 0.45;
    inp.airspeedMS = 0.45 * 340.294;
    inp.alphaRad = (5 * Math.PI) / 180;
    f16Engine.evaluate(inp, baseL);
    expect(baseL.activeFidelity).toBe('wind_tunnel');
    expect(baseL.tableWeight).toBe(1);
    expect(baseL.tableEvaluated).toBe(true);
    expect(baseL.fallbackEvaluated).toBe(false);

    // 深失速区 alpha = 60 deg 仍在 NASA TP-1538 真实风洞核心域内
    inp.alphaRad = (60 * Math.PI) / 180;
    f16Engine.evaluate(inp, baseL);
    expect(baseL.activeFidelity).toBe('wind_tunnel');
    expect(baseL.tableWeight).toBe(1);

    // 合成超声速区 Mach 0.85：主表权重严格为 0（禁止表外外推），合成扩展层生效并明确标 synthetic_extension
    inp.mach = 0.85;
    inp.airspeedMS = 0.85 * 328.0;
    inp.alphaRad = (5 * Math.PI) / 180;
    f16Engine.evaluate(inp, baseL);
    expect(baseL.tableWeight).toBe(0);
    expect(baseL.tableEvaluated).toBe(false);
    expect(baseL.fallbackEvaluated).toBe(true);
    expect(baseL.activeFidelity).toBe('synthetic_extension');
  });

  it('4. Instantiates all 5 propulsion & vehicle configurations cleanly via AssetLoader', () => {
    const engineMap: Record<string, unknown> = {
      f110_aven_parametric: loadJson('assets/engines/f110_aven_parametric.json'),
      f404_harv_vanes: loadJson('assets/engines/f404_harv_vanes.json'),
      al41f1s_canted: loadJson('assets/engines/al41f1s_canted.json')
    };

    const f16Units = buildAirframeTurbofanUnits(loadJson('assets/airframes/f16_baseline.json'), engineMap);
    expect(f16Units.length).toBe(1);
    expect(f16Units[0]!.nozzle.axisCount).toBe(2);

    const harvUnits = buildAirframeTurbofanUnits(loadJson('assets/airframes/fa18_harv_tvc.json'), engineMap);
    expect(harvUnits.length).toBe(2);

    const su35Units = buildAirframeTurbofanUnits(loadJson('assets/airframes/su35_illustrative.json'), engineMap);
    expect(su35Units.length).toBe(2);
    expect(su35Units[0]!.nozzle.axisCount).toBe(1);
    expect(su35Units[1]!.nozzle.axisCount).toBe(1);

    const sr = buildVehiclePhysicsComponents(
      loadJson('assets/vehicles/generic_sr_tvc_vehicle.json'),
      loadJson('assets/engines/sr_tvc_motor.json')
    );
    expect(sr.jetVanes).toBeDefined();
    expect(sr.jetVanes!.vaneCount).toBe(4);

    const mr = buildVehiclePhysicsComponents(
      loadJson('assets/vehicles/generic_mr_glide_vehicle.json'),
      loadJson('assets/engines/mr_glide_motor.json')
    );
    expect(mr.jetVanes).toBeUndefined();
    expect(mr.motor.config.burnTimeSec).toBe(11.0);
  });
});
