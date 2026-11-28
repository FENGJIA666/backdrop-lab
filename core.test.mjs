import assert from 'node:assert/strict';
import test from 'node:test';
import { experimentSplit, extractFeatures, predict, runExperiment, sampleImage } from './core.mjs';

test('scene renderer emits reproducible, varied 64 × 64 opaque RGBA pixels without a label', () => {
  const image = sampleImage('circle', 'blue');
  assert.deepEqual(Object.keys(image).sort(), ['data', 'height', 'width']);
  assert.equal(image.width, 64);
  assert.equal(image.height, 64);
  assert.ok(image.data instanceof Uint8ClampedArray);
  assert.equal(image.data.length, 64 * 64 * 4);
  assert.ok(image.data.every((v, i) => i % 4 !== 3 || v === 255));
  assert.deepEqual(image, sampleImage('circle', 'blue', 42));
  assert.notDeepEqual(image.data, sampleImage('circle', 'blue', 43).data);
  assert.notDeepEqual(image.data, sampleImage('triangle', 'blue', 42).data);
  const flipped = sampleImage('circle', 'amber', 42);
  assert.notDeepEqual(image.data.slice(0, 3), flipped.data.slice(0, 3));
  const sameForeground = image.data.filter((v, i) => i % 4 === 0 && v > 235 && flipped.data[i] === v);
  assert.ok(sameForeground.length > 300, 'paired render retains the foreground interior');
});

test('manifests balance classes, pair fresh scenes and preserve all original samples after additions', () => {
  for (const seed of [0, 42, 0xffffffff]) {
    const initial = experimentSplit({ seed });
    const full = experimentSplit({ seed, counterexamples: 64 });
    assert.deepEqual(full.train.slice(0, 64), initial.train);
    assert.deepEqual(full.aligned, initial.aligned);
    assert.deepEqual(full.flipped, initial.flipped);
    const trainingSeeds = new Set(full.train.map(item => item.seed));
    assert.equal(trainingSeeds.size, 128);
    assert.equal(new Set(full.aligned.map(item => item.seed)).size, 64);
    for (const [i, item] of full.aligned.entries()) {
      const paired = full.flipped[i];
      assert.ok(!trainingSeeds.has(item.seed), 'training and evaluation must never share a scene');
      assert.equal(item.seed, paired.seed);
      assert.equal(item.shape, paired.shape);
      assert.notEqual(item.background, paired.background);
    }
    for (const rows of [full.train.slice(0, 64), full.train.slice(64), full.aligned, full.flipped]) {
      assert.equal(rows.length, 64);
      assert.equal(rows.filter(row => row.shape === 'circle').length, 32);
      assert.equal(rows.filter(row => row.background === 'blue').length, 32);
    }
    const aligned = row => (row.shape === 'circle') === (row.background === 'blue');
    assert.ok(full.train.slice(0, 64).every(aligned));
    assert.ok(full.aligned.every(aligned));
    assert.ok(full.train.slice(64).every(row => !aligned(row)));
    assert.ok(full.flipped.every(row => !aligned(row)));
  }
  const original = new Set(experimentSplit({ seed: 42 }).aligned.map(item => item.seed));
  assert.ok(experimentSplit({ seed: 43 }).aligned.every(item => !original.has(item.seed)));
});

test('features and predictions use only raw pixels and ignore contradictory metadata', () => {
  const model = runExperiment({ counterexamples: 64 }).model;
  const image = sampleImage('circle', 'amber', 18);
  const bare = { width: 64, height: 64, data: new Uint8ClampedArray(image.data) };
  const fake = { ...bare, shape: 'triangle', background: 'blue', seed: 999, label: 'triangle' };
  assert.deepEqual(extractFeatures(bare), extractFeatures(fake));
  assert.deepEqual(predict(model, bare), predict(model, fake));
  assert.equal(predict(model, fake).label, 'circle');
  const triangle = sampleImage('triangle', 'amber', 18);
  assert.equal(predict(model, { ...fake, data: triangle.data }).label, 'triangle');
  const f = extractFeatures(bare);
  assert.ok(f.backgroundTone > 0);
  assert.ok(extractFeatures(sampleImage('circle', 'blue', 18)).backgroundTone < 0);
  assert.ok(f.silhouetteFill > extractFeatures(triangle).silhouetteFill);
  const { probabilities } = predict(model, bare);
  const logOdds = model.intercept + model.weights.backgroundTone * f.backgroundTone
    + model.weights.silhouetteFill * (f.silhouetteFill - 0.65);
  assert.ok(Math.abs(probabilities.triangle - 1 / (1 + Math.exp(-logOdds))) < 1e-12);
});

test('default lesson moves from backdrop shortcut through a mixed result to accurate shape decisions', () => {
  const baseline = runExperiment();
  const partial = runExperiment({ counterexamples: 16 });
  const repaired = runExperiment({ counterexamples: 64 });
  assert.deepEqual(baseline, runExperiment({ counterexamples: 0, seed: 42 }));
  assert.deepEqual(partial.training, { base: 64, added: 16, total: 80 });
  assert.deepEqual(repaired.training, { base: 64, added: 64, total: 128 });
  for (const run of [baseline, partial, repaired]) {
    assert.deepEqual(run.aligned, { correct: 64, total: 64, accuracy: 1 });
    for (const group of ['aligned', 'flipped']) {
      const actual = run.examples[group].map(item => {
        const result = predict(run.model, sampleImage(item.shape, item.background, item.seed));
        assert.equal(item.label, result.label);
        assert.equal(item.confidence, result.confidence);
        assert.equal(item.correct, item.shape === result.label);
        assert.ok(Math.abs(result.probabilities.circle + result.probabilities.triangle - 1) < 1e-12);
        assert.equal(result.probabilities[result.label], result.confidence);
        return item.correct;
      }).filter(Boolean).length;
      assert.equal(run[group].correct, actual);
      assert.equal(run[group].accuracy, actual / 64);
    }
  }
  assert.equal(baseline.flipped.correct, 0);
  assert.equal(partial.flipped.correct, 36);
  assert.equal(repaired.flipped.correct, 64);
  assert.ok(Math.abs(repaired.model.weights.backgroundTone) < Math.abs(baseline.model.weights.backgroundTone));
});

test('endpoints reproduce the behavior on additional independently seeded synthetic scenes', () => {
  for (const seed of [0, 1, 191, 123456, 0xffffffff]) {
    const baseline = runExperiment({ seed });
    const repaired = runExperiment({ seed, counterexamples: 64 });
    assert.deepEqual([baseline.aligned.correct, baseline.flipped.correct], [64, 0]);
    assert.deepEqual([repaired.aligned.correct, repaired.flipped.correct], [64, 64]);
  }
});

test('supports odd counts, integer boundary seeds, and rejects unsupported arguments', () => {
  const run = runExperiment({ counterexamples: 1, seed: 0xffffffff });
  assert.deepEqual(run.training, { base: 64, added: 1, total: 65 });
  assert.equal(run.seed, 0xffffffff);
  for (const n of [-1, 65, 0.5, NaN, '16']) assert.throws(() => runExperiment({ counterexamples: n }), RangeError);
  for (const seed of [-1, 2 ** 32, 0.5, NaN, '42']) {
    assert.throws(() => runExperiment({ seed }), RangeError);
    assert.throws(() => sampleImage('circle', 'blue', seed), RangeError);
  }
  assert.throws(() => sampleImage('hexagon', 'blue'), TypeError);
  assert.throws(() => sampleImage('circle', 'green'), TypeError);
  assert.throws(() => extractFeatures({ width: 32, height: 32, data: [] }), TypeError);
});
