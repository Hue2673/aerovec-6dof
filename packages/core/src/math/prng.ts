/**
 * 确定性带种子伪随机数发生器（Mulberry32 / SplitMix32 + 缓存 Box-Muller 标准正态采样）。
 * 物理内核全局禁用 Math.random，所有随机扰动与传感器噪声均由本模块在离散采样边界生成并 ZOH。
 */

export class SeededPRNG {
  private state: number;
  private hasSpareGaussian = false;
  private spareGaussian = 0;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  /** 保存快照状态（用于 1 Hz 完整状态恢复与确定性重放） */
  public getState(): { state: number; hasSpareGaussian: boolean; spareGaussian: number } {
    return {
      state: this.state,
      hasSpareGaussian: this.hasSpareGaussian,
      spareGaussian: this.spareGaussian
    };
  }

  /** 恢复快照状态 */
  public setState(snapshot: { state: number; hasSpareGaussian: boolean; spareGaussian: number }): void {
    this.state = snapshot.state >>> 0;
    this.hasSpareGaussian = snapshot.hasSpareGaussian;
    this.spareGaussian = snapshot.spareGaussian;
  }

  /** 返回 [0, 1) 均匀分布双精度浮点数 */
  public nextUniform(): number {
    let t = (this.state = (this.state + 0x6d2b79f5) | 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** 返回均值为 0、方差为 1 的标准高斯随机样本 */
  public nextGaussian(): number {
    if (this.hasSpareGaussian) {
      this.hasSpareGaussian = false;
      return this.spareGaussian;
    }
    let u1 = this.nextUniform();
    while (u1 <= 1e-15) {
      u1 = this.nextUniform();
    }
    const u2 = this.nextUniform();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const angle = 2.0 * Math.PI * u2;
    this.spareGaussian = mag * Math.sin(angle);
    this.hasSpareGaussian = true;
    return mag * Math.cos(angle);
  }
}
