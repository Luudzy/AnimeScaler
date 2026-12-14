import test from 'node:test';
import assert from 'node:assert/strict';
import { AdaptiveQualityController } from '../src/core/adaptive-quality.js';
import { sanitizeNativeStats } from '../src/content/native-host-client.js';

test('RTX switches respect wall-clock holds, tail bounds and reset', () => {
  const c = new AdaptiveQualityController();
  assert.equal(c.record(500, 16, {nowMs: 10}).level, 1);
  for (let i = 0; i < 100; i++) assert.equal(c.record(500, 16, {nowMs:20+i}).changed, false);
  assert.equal(c.rtxWindow.length, 60);
  assert.equal(c.record(501, 16, {nowMs:1210}).level, 2);
  c.reset();
  assert.equal(c.record(15, 16, {nowMs:1300}).p99, 15);
});

test('memory pressure vetoes recovery without forcing a downgrade', () => {
  const c = new AdaptiveQualityController({initialLevel:2, recoverySamples:3});
  for (let i = 0; i < 80; i++) assert.equal(c.record(2, 16, {nowMs:i, freeRatio:.05}).level, 2);
  for (let i = 0; i < 4; i++) c.record(2, 16, {nowMs:100+i, freeRatio:.5});
  assert.equal(c.level, 1);
});

test('native telemetry rejects invalid and unknown fields', () => {
  assert.deepEqual(sanitizeNativeStats({freeRatio:2, preMs:-1, uploadMs:1, cudaGraph:true, secret:'x', postMs:Infinity}),
    {uploadMs:1, cudaGraph:true});
});
