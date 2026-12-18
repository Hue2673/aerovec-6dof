import { describe, expect, it, vi } from 'vitest';
import {
  AdditiveBlending,
  BoxGeometry,
  Color,
  DataTexture,
  Group,
  InstancedMesh,
  Mesh,
  MeshStandardMaterial,
  ShaderMaterial,
  Vector3
} from 'three';
import {
  computeCockpitBuffetOffset,
  disposeObjectTree,
  resolveQualityProfile
} from '../src/render/FlightScene.js';
import {
  ACES_TONEMAP_GLSL,
  createAfterburnerPlumeMaterial,
  createFighterRig,
  createMergedMissileGeometry,
  createMilitaryAirframeMaterial,
  mergeStaticGeometries
} from '../src/render/airframeBuilder.js';
import {
  computeGlocVignetteAlpha,
  getFidelityBadgeStyle,
  HUD_CONTEXT_ATTRIBUTES,
  HudCanvas
} from '../src/hud/HudCanvas.js';
import {
  estimateUncappedFps,
  formatPerfBadgeText,
  syncPerfBadgeDom
} from '../src/App.js';

describe('DCS Visual Upgrade: Quality Budgets, Texture Disposal & Avionics Tokens', () => {
  it('1. resolveQualityProfile unlocks retina DPR (2.5x), hardware MSAA & anisotropy on standard tier while preserving eco 1.0x tier', () => {
    const desktopStd = resolveQualityProfile('standard', false);
    const mobileStd = resolveQualityProfile('standard', true);
    const mobileEco = resolveQualityProfile('eco', true);
    const desktopEco = resolveQualityProfile('eco', false);

    // 标准高清档：移动端与桌面端均对齐原生视网膜清晰度 + MSAA + 4x 各向异性过滤
    expect(desktopStd.maxPixelRatio).toBe(2.5);
    expect(mobileStd.maxPixelRatio).toBe(2.5);
    expect(desktopStd.antialias).toBe(true);
    expect(mobileStd.antialias).toBe(true);
    expect(desktopStd.anisotropy).toBe(4);
    expect(mobileStd.anisotropy).toBe(4);
    expect(mobileStd.cloudCount).toBeLessThan(desktopStd.cloudCount);
    expect(mobileStd.enableWingtipTrails).toBe(true);

    // 省电档：维持 1.0x 低像素倍率供弱机切换
    expect(mobileEco.maxPixelRatio).toBe(1.0);
    expect(desktopEco.maxPixelRatio).toBe(1.0);
    expect(mobileEco.antialias).toBe(false);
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

  it('4. Static airframe batching caps per-aircraft draw calls across F-16, HARV & Su-35 and merges missiles to 1 geometry', () => {
    const sunDir = new Vector3(0.58, 0.56, 0.59).normalize();
    const fogCol = new Color(0xb6cad9);
    const caps: readonly { kind: 'f16' | 'fa18_harv' | 'su35'; maxVisibleMeshes: number; nozzles: number }[] = [
      { kind: 'f16', maxVisibleMeshes: 9, nozzles: 1 },
      { kind: 'fa18_harv', maxVisibleMeshes: 12, nozzles: 2 },
      { kind: 'su35', maxVisibleMeshes: 12, nozzles: 2 }
    ];

    for (const cfg of caps) {
      const rig = createFighterRig(cfg.kind, null, sunDir, fogCol, 0.000045);
      expect(rig.staticMeshCount).toBe(1);
      expect(rig.nozzles.length).toBe(cfg.nozzles);
      expect(rig.cockpitFrame.visible).toBe(false);

      // 模拟飞行态（起落架收起，加力点火）：统计全部可见 Mesh 数量（即单机 Draw Call 上限）
      rig.gearGroup.visible = false;
      for (const nz of rig.nozzles) {
        nz.plumeMesh.visible = true;
      }
      let visibleMeshes = 0;
      rig.root.traverse((obj) => {
        if ((obj as Mesh).isMesh) {
          let cur: typeof obj | null = obj;
          let vis = true;
          while (cur) {
            if (!cur.visible) {
              vis = false;
              break;
            }
            cur = cur.parent;
          }
          if (vis) visibleMeshes++;
        }
      });
      expect(visibleMeshes).toBeLessThanOrEqual(cfg.maxVisibleMeshes);
      disposeObjectTree(rig.root);
    }

    // 验证合并几何器与单几何验证弹（InstancedMesh 1 DC）
    const boxA = new BoxGeometry(1, 1, 1);
    const boxB = new BoxGeometry(2, 1, 1);
    const spyA = vi.spyOn(boxA, 'dispose');
    const spyB = vi.spyOn(boxB, 'dispose');
    const merged = mergeStaticGeometries([
      { geometry: boxA, color: 0x7b8996, metalness: 0.2 },
      { geometry: boxB, color: 0x3d4652, metalness: 0.7 }
    ]);
    expect(spyA).toHaveBeenCalledTimes(1);
    expect(spyB).toHaveBeenCalledTimes(1);
    expect(merged.getAttribute('position').count).toBeGreaterThan(0);
    expect(merged.getAttribute('normal').count).toBe(merged.getAttribute('position').count);
    expect(merged.getAttribute('aColorMetal').itemSize).toBe(4);
    merged.dispose();

    const missileGeo = createMergedMissileGeometry(false);
    expect(missileGeo.getAttribute('position').count).toBeGreaterThan(0);
    expect(missileGeo.getAttribute('aColorMetal').itemSize).toBe(4);
    missileGeo.dispose();
  });

  it('5. Single-draw-call volumetric afterburner & airframe shaders include single-pass ACES tonemapping and Mach diamond layering', () => {
    expect(ACES_TONEMAP_GLSL).toContain('acesToneMap');
    const { material, uniforms } = createAfterburnerPlumeMaterial();
    expect(material).toBeInstanceOf(ShaderMaterial);
    expect(material.transparent).toBe(true);
    expect(material.depthWrite).toBe(false);
    expect(material.blending).toBe(AdditiveBlending);
    expect(uniforms.uTime.value).toBe(0);
    expect(uniforms.uIntensity.value).toBe(0);
    expect(uniforms.uAfterburner.value).toBe(0);
    expect(material.fragmentShader).toContain('machDiamond');
    expect(material.fragmentShader).toContain('uAfterburner');
    expect(material.fragmentShader).toContain('acesToneMap');
    material.dispose();

    const afMat = createMilitaryAirframeMaterial(null, new Vector3(0.5, 0.6, 0.5), new Color(0x94bede), 0.00002);
    expect(afMat.fragmentShader).toContain('acesToneMap');
    afMat.dispose();
  });

  it('6. HudCanvas enforces alpha:true without desynchronized:true, aligns mobile high DPR up to 2.5x, and computes bounded G-LOC & buffet', () => {
    expect(HUD_CONTEXT_ATTRIBUTES.alpha).toBe(true);
    expect('desynchronized' in HUD_CONTEXT_ATTRIBUTES).toBe(false);

    // 拦截 canvas.getContext 调用，硬性验证绝不会传入 desynchronized: true，且移动端 DPR=2.5 下画布对齐原生锐度
    const mockCtx = {
      setTransform: vi.fn(),
      clearRect: vi.fn()
    } as unknown as CanvasRenderingContext2D;
    const getContextSpy = vi.fn().mockReturnValue(mockCtx);
    const mockCanvas = {
      clientWidth: 844,
      clientHeight: 390,
      width: 0,
      height: 0,
      getContext: getContextSpy
    } as unknown as HTMLCanvasElement;

    const origWin = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 2.75 };
    try {
      const hud = new HudCanvas(mockCanvas);
      expect(getContextSpy).toHaveBeenCalledTimes(1);
      const [ctxType, ctxOpts] = getContextSpy.mock.calls[0]!;
      expect(ctxType).toBe('2d');
      expect(ctxOpts).toEqual({ alpha: true });
      expect((ctxOpts as Record<string, unknown>).desynchronized).toBeUndefined();
      // 844x390 @ min(2.75, 2.5) = 2110x975，彻底消除与 DOM 字体的清晰度割裂
      expect(mockCanvas.width).toBe(2110);
      expect(mockCanvas.height).toBe(975);
      hud.setVisible(false);
    } finally {
      if (origWin === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = origWin;
    }

    // 高过载（>5.5G）压暗与大迎角（>18°）座舱抖振边界验证
    expect(computeGlocVignetteAlpha(1.0)).toBe(0);
    expect(computeGlocVignetteAlpha(5.5)).toBe(0);
    expect(computeGlocVignetteAlpha(7.5)).toBeGreaterThan(0.15);
    expect(computeGlocVignetteAlpha(12.0)).toBeLessThanOrEqual(0.56);

    const out = { x: 1, y: 1 };
    computeCockpitBuffetOffset(12, 2.0, 1.5, out);
    expect(out.x).toBe(0);
    expect(out.y).toBe(0);
    computeCockpitBuffetOffset(32, 6.8, 1.5, out);
    expect(Math.hypot(out.x, out.y)).toBeGreaterThan(0);
    expect(Math.hypot(out.x, out.y)).toBeLessThan(0.03);
  });

  it('7. Performance badge updates at 2Hz directly via DOM ref with zero React re-renders and dynamic uncapped FPS tracking', () => {
    // 60Hz VSync 满帧时实时动态推算无锁帧率（支持 GPU timer / 硬件校准倍率 / 主线程耗时），低于 55 FPS 不虚报
    expect(estimateUncappedFps(59.6, 1.24, 0.78)).toBe(382);
    expect(estimateUncappedFps(59.6, 2.5, 1.5)).toBe(217);
    expect(estimateUncappedFps(59.6, 1.2, 0.8, 3.6)).toBe(250);
    expect(estimateUncappedFps(59.6, 1.1, 0.9, null, 2.5)).toBe(200);
    expect(estimateUncappedFps(10.2, 4.3, 2.8)).toBe(10);

    expect(formatPerfBadgeText(59.6, 18, 1.24, 0.78)).toBe(
      '60 FPS · 无锁 ~382 · 18DC · 1.2+0.8ms'
    );
    expect(formatPerfBadgeText(60, 18, 1.24, 0.78, { gpuMs: 3.6 })).toBe(
      '60 FPS · 无锁 ~250 · 18DC · GPU 3.6ms'
    );
    expect(formatPerfBadgeText(60, 18, 1.24, 0.78, { activeBenchFps: 184.4 })).toBe(
      '60 FPS · 实测 184 · 18DC · 1.2+0.8ms'
    );

    let writeCount = 0;
    let latestText: string | null = null;
    const domRef = {
      get textContent() {
        return latestText;
      },
      set textContent(v: string | null) {
        writeCount++;
        latestText = v;
      }
    };

    // 模拟 60Hz 主循环连续跑 2.05 秒（步长 16.67ms，共 123 帧），2Hz (500ms) 门控应仅触发 4 次直接 DOM 写入且随单帧耗时动态变化
    let lastUpdate = 0;
    for (let i = 1; i <= 123; i++) {
      const nowMs = i * (1000 / 60);
      const dynamicSceneMs = i > 60 ? 2.4 : 1.2;
      lastUpdate = syncPerfBadgeDom(domRef, lastUpdate, nowMs, 60, 19, dynamicSceneMs, 0.9, 500);
    }
    expect(writeCount).toBe(4);
    expect(latestText).toBe('60 FPS · 无锁 ~256 · 19DC · 2.4+0.9ms');
  });
});
