import { useCallback, useEffect, useState } from 'react';

interface OrientationWithLock {
  lock?: (orientation: 'landscape' | 'landscape-primary' | 'any') => Promise<void>;
  unlock?: () => void;
  addEventListener?: (type: string, listener: () => void) => void;
  removeEventListener?: (type: string, listener: () => void) => void;
}

interface FullscreenElementExt extends HTMLElement {
  webkitRequestFullscreen?: () => Promise<void> | void;
}

interface FullscreenDocumentExt extends Document {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
}

export interface FullscreenLandscapeState {
  readonly isFullscreen: boolean;
  readonly isPortrait: boolean;
  readonly landscapeLocked: boolean;
  readonly fullscreenSupported: boolean;
  readonly enterFullscreenLandscape: () => Promise<boolean>;
  readonly exitFullscreen: () => Promise<void>;
  readonly toggleFullscreen: () => Promise<void>;
}

function getFullscreenActive(): boolean {
  if (typeof document === 'undefined') return false;
  const doc = document as FullscreenDocumentExt;
  return Boolean(doc.fullscreenElement || doc.webkitFullscreenElement);
}

function getPortraitState(): boolean {
  if (typeof window === 'undefined') return false;
  return window.innerHeight > window.innerWidth;
}

function getFullscreenSupported(): boolean {
  if (typeof document === 'undefined') return false;
  const el = document.documentElement as FullscreenElementExt;
  return Boolean(el.requestFullscreen || el.webkitRequestFullscreen);
}

/**
 * 管理浏览器全屏切换与默认横屏锁定：
 * - 切入全屏时自动尝试通过 Screen Orientation API 锁定 landscape；
 * - ESC/系统手势退出全屏时同步复位 landscapeLocked 并解除方向锁定；
 * - 同时监听 fullscreenchange、screen.orientation.change 与 resize，实时更新竖屏状态。
 */
export function useFullscreenLandscape(): FullscreenLandscapeState {
  const [isFullscreen, setIsFullscreen] = useState<boolean>(getFullscreenActive);
  const [isPortrait, setIsPortrait] = useState<boolean>(getPortraitState);
  const [landscapeLocked, setLandscapeLocked] = useState<boolean>(false);
  const fullscreenSupported = getFullscreenSupported();

  const tryLockLandscape = useCallback(async (): Promise<boolean> => {
    if (typeof screen === 'undefined') return false;
    const orientation = screen.orientation as unknown as OrientationWithLock | undefined;
    if (!orientation?.lock) return false;
    try {
      await orientation.lock('landscape');
      setLandscapeLocked(true);
      return true;
    } catch {
      setLandscapeLocked(false);
      return false;
    }
  }, []);

  const unlockOrientationSafe = useCallback(() => {
    try {
      const orientation = typeof screen !== 'undefined'
        ? (screen.orientation as unknown as OrientationWithLock | undefined)
        : undefined;
      orientation?.unlock?.();
    } catch {
      // ignore unlock errors
    }
    setLandscapeLocked(false);
  }, []);

  const enterFullscreenLandscape = useCallback(async (): Promise<boolean> => {
    if (typeof document === 'undefined') return false;
    const el = document.documentElement as FullscreenElementExt;
    try {
      if (el.requestFullscreen) {
        await el.requestFullscreen();
      } else if (el.webkitRequestFullscreen) {
        await el.webkitRequestFullscreen();
      }
    } catch {
      // ignore rejection in headless/sandboxed environments
    }
    const active = getFullscreenActive();
    if (active) {
      await tryLockLandscape();
    }
    setIsFullscreen(active);
    setIsPortrait(getPortraitState());
    return active;
  }, [tryLockLandscape]);

  const exitFullscreen = useCallback(async (): Promise<void> => {
    if (typeof document === 'undefined') return;
    const doc = document as FullscreenDocumentExt;
    try {
      if (doc.fullscreenElement && doc.exitFullscreen) {
        await doc.exitFullscreen();
      } else if (doc.webkitFullscreenElement && doc.webkitExitFullscreen) {
        await doc.webkitExitFullscreen();
      }
    } catch {
      // ignore exit failure in headless/sandbox environments
    }
    unlockOrientationSafe();
    setIsFullscreen(getFullscreenActive());
  }, [unlockOrientationSafe]);

  const toggleFullscreen = useCallback(async (): Promise<void> => {
    if (getFullscreenActive()) {
      await exitFullscreen();
    } else {
      await enterFullscreenLandscape();
    }
  }, [enterFullscreenLandscape, exitFullscreen]);

  useEffect(() => {
    const onFsChange = () => {
      const active = getFullscreenActive();
      setIsFullscreen(active);
      setIsPortrait(getPortraitState());
      if (active) {
        void tryLockLandscape();
      } else {
        unlockOrientationSafe();
      }
    };
    const onResize = () => {
      setIsPortrait(getPortraitState());
    };

    const orientation =
      typeof screen !== 'undefined'
        ? (screen.orientation as unknown as OrientationWithLock | undefined)
        : undefined;

    document.addEventListener('fullscreenchange', onFsChange);
    document.addEventListener('webkitfullscreenchange', onFsChange);
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', onResize);
    orientation?.addEventListener?.('change', onResize);

    return () => {
      document.removeEventListener('fullscreenchange', onFsChange);
      document.removeEventListener('webkitfullscreenchange', onFsChange);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('orientationchange', onResize);
      orientation?.removeEventListener?.('change', onResize);
    };
  }, [tryLockLandscape, unlockOrientationSafe]);

  return {
    isFullscreen,
    isPortrait,
    landscapeLocked,
    fullscreenSupported,
    enterFullscreenLandscape,
    exitFullscreen,
    toggleFullscreen
  };
}
