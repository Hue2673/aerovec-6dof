import { describe, expect, it, vi } from 'vitest';
import {
  BoxGeometry,
  DataTexture,
  Group,
  InstancedMesh,
  Mesh,
  MeshStandardMaterial
} from 'three';
import {
  disposeObjectTree,
  resolveQualityProfile
} from '../src/render/FlightScene.js';
import {
  getFidelityBadgeStyle
} from '../src/hud/HudCanvas.js';

describe('DCS Visual Upgrade: Quality Budgets, Texture Disposal & Avionics Tokens', () => {
  it('1. resolveQualityProfile enforces low-end mobile pixelRatio, cloud instance count, and eco wingtip trail budget', () => {
    const desktopStd = resolveQualityProfile('standard', false);
    const mobileStd = resolveQualityProfile('standard', true);
    const mobileEco = resolveQualityProfile('eco', true);
    const desktopEco = resolveQualityProfile('eco', false);

    expect(desktopStd.maxPixelRatio).toBeLessThanOrEqual(1.5);
    expect(mobileStd.maxPixelRatio).toBeLessThanOrEqual(1.25);
    expect(mobileStd.cloudCount).toBeLessThan(desktopStd.cloudCount);
    expect(mobileStd.enableWingtipTrails).toBe(true);

    expect(mobileEco.maxPixelRatio).toBe(1.0);
    expect(desktopEco.maxPixelRatio).toBe(1.0);
    expect(mobileEco.cloudCount).toBeLessThan(mobileStd.cloudCount);
    expect(mobileEco.enableWingtipTrails).toBe(false);
  });

  it('2. disposeObjectTree deduplicates and disposes procedural textures alongside geometries and materials', () => {
    const root = new Group();
    const sharedGeo = new BoxGeometry(1, 1, 1);
    const sharedTex = new DataTexture(new Uint8Array(4), 1, 1);
    const uniqueTex = new DataTexture(new Uint8Array(4), 1, 1);

    const matA = new MeshStandardMaterial({ map: sharedTex, roughnessMap: uniqueTex });
    const matB = new MeshStandardMaterial({ map: sharedTex });

    const texSpyShared = vi.spyOn(sharedTex, 'dispose');
    const texSpyUnique = vi.spyOn(uniqueTex, 'dispose');
    const matSpyA = vi.spyOn(matA, 'dispose');
    const matSpyB = vi.spyOn(matB, 'dispose');
    const geoSpy = vi.spyOn(sharedGeo, 'dispose');

    root.add(new Mesh(sharedGeo, matA));
    root.add(new InstancedMesh(sharedGeo, matB, 8));

    const stats = disposeObjectTree(root);
    expect(stats.geometries).toBe(1);
    expect(stats.materials).toBe(2);
    expect(stats.textures).toBe(2);
    expect(texSpyShared).toHaveBeenCalledTimes(1);
    expect(texSpyUnique).toHaveBeenCalledTimes(1);
    expect(matSpyA).toHaveBeenCalledTimes(1);
    expect(matSpyB).toHaveBeenCalledTimes(1);
    expect(geoSpy).toHaveBeenCalledTimes(1);
  });

  it('3. DCS fidelity badge palette returns distinct semantic border/text tokens for all fidelity tags', () => {
    const wt = getFidelityBadgeStyle('wind_tunnel');
    const syn = getFidelityBadgeStyle('synthetic_extension');
    const ill = getFidelityBadgeStyle('illustrative');
    const open = getFidelityBadgeStyle('parametric_open');

    expect(wt.labelEn).toBe('WIND TUNNEL');
    expect(syn.labelEn).toBe('SYNTHETIC');
    expect(ill.labelEn).toBe('ILLUSTRATIVE');
    expect(open.labelEn).toBe('PARAMETRIC');
    expect(new Set([wt.border, syn.border, ill.border, open.border]).size).toBe(4);
  });
});
