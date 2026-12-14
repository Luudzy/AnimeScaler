export class AdaptiveQualityController {
  constructor({
    initialLevel = 0,
    maxLevel = 7,
    overloadSamples = 8,
    recoverySamples = 90,
    cooldownSamples = 30,
    alpha = 0.2,
    overloadRatio = 0.92,
    recoveryRatio = 0.55,
  } = {}) {
    this.level = Math.max(0, Math.min(maxLevel, initialLevel));
    this.maxLevel = Math.max(0, maxLevel);
    this.overloadSamples = Math.max(1, overloadSamples);
    this.recoverySamples = Math.max(1, recoverySamples);
    this.cooldownSamples = Math.max(0, cooldownSamples);
    this.alpha = Math.max(0.01, Math.min(1, alpha));
    this.overloadRatio = overloadRatio;
    this.recoveryRatio = recoveryRatio;
    this.emaMs = null;
    this.overloadCount = 0;
    this.recoveryCount = 0;
    this.cooldown = 0;
    this.rtxWindow = [];
    this.holdUntilMs = 0;
  }

  reset(level = 0) {
    this.level = Math.max(0, Math.min(this.maxLevel, level));
    this.emaMs = null;
    this.overloadCount = 0;
    this.recoveryCount = 0;
    this.cooldown = 0;
    this.rtxWindow = [];
    this.holdUntilMs = 0;
  }

  record(processMs, frameIntervalMs, rtx = null) {
    if (!Number.isFinite(rtx?.nowMs) || !Number.isFinite(processMs) || processMs < 0 ||
        !Number.isFinite(frameIntervalMs) || frameIntervalMs <= 0) {
      return this.recordLatency(processMs, frameIntervalMs);
    }
    // A single long frame must not start a cascade of engine switches.
    this.rtxWindow.push(processMs);
    if (this.rtxWindow.length > 60) this.rtxWindow.shift();
    const sorted = this.rtxWindow.slice().sort((a, b) => a - b);
    const p95 = sorted[Math.ceil(sorted.length * 0.95) - 1];
    const p99 = sorted[Math.ceil(sorted.length * 0.99) - 1];
    if (rtx.nowMs < this.holdUntilMs) {
      return { changed:false, level:this.level, emaMs:this.emaMs, p95, p99 };
    }
    // Use the tail as a veto on recovery, never downscale on a percentile alone.
    const pressure = Number.isFinite(rtx.freeRatio) && rtx.freeRatio >= 0 && rtx.freeRatio < .12;
    const veto = pressure || (sorted.length >= 20 && p95 > frameIntervalMs * .9);
    const before = this.level;
    const result = this.recordLatency(processMs, frameIntervalMs, veto);
    if (result.changed) {
      this.holdUntilMs = rtx.nowMs + (result.level > before ? 1200 : 3000);
      this.cooldown = 0;
      this.rtxWindow.length = 0;
      this.emaMs = null;
    }
    return { ...result, p95, p99 };
  }

  recordLatency(processMs, frameIntervalMs, vetoRecovery = false) {
    if (!Number.isFinite(processMs) || processMs < 0 || !Number.isFinite(frameIntervalMs) || frameIntervalMs <= 0) {
      return { changed: false, level: this.level, emaMs: this.emaMs };
    }

    this.emaMs = this.emaMs == null
      ? processMs
      : this.alpha * processMs + (1 - this.alpha) * this.emaMs;

    // A cooldown measured in frames can last minutes at multi-second inference
    // times. Let severe overload step down without waiting for more samples.
    if (processMs > Math.max(250, frameIntervalMs * 4) && this.level < this.maxLevel) {
      this.level += 1;
      this.overloadCount = 0;
      this.recoveryCount = 0;
      this.emaMs = processMs;
      this.cooldown = this.cooldownSamples;
      return { changed: true, level: this.level, emaMs: this.emaMs };
    }

    if (this.cooldown > 0) {
      this.cooldown -= 1;
      return { changed: false, level: this.level, emaMs: this.emaMs };
    }

    if (this.emaMs > frameIntervalMs * this.overloadRatio) {
      this.overloadCount += 1;
      this.recoveryCount = 0;
      if (this.overloadCount >= this.overloadSamples && this.level < this.maxLevel) {
        this.level += 1;
        this.overloadCount = 0;
        this.cooldown = this.cooldownSamples;
        return { changed: true, level: this.level, emaMs: this.emaMs };
      }
    } else if (!vetoRecovery && this.emaMs < frameIntervalMs * this.recoveryRatio) {
      this.recoveryCount += 1;
      this.overloadCount = 0;
      if (this.recoveryCount >= this.recoverySamples && this.level > 0) {
        this.level -= 1;
        this.recoveryCount = 0;
        this.cooldown = this.cooldownSamples;
        return { changed: true, level: this.level, emaMs: this.emaMs };
      }
    } else {
      this.overloadCount = 0;
      this.recoveryCount = 0;
    }

    return { changed: false, level: this.level, emaMs: this.emaMs };
  }
}
