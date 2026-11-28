// A deterministic, browser-native binary image classifier. Only the training step sees labels.
const SIZE = 64;
const DEFAULT_SEED = 42;
const BASE_COUNT = 64;
const TEST_COUNT = 64;
const SHAPES = ['circle', 'triangle'];
const PALETTE = { blue: [65, 139, 199], amber: [226, 157, 71] };

function checkSeed(seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new RangeError('seed must be an integer from 0 through 4294967295');
  }
}

// Both multipliers are odd; this permutation assigns disjoint scene seeds to disjoint indices.
function mix32(value) {
  value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
  return (value ^ (value >>> 16)) >>> 0;
}

function randomStream(seed) {
  let state = seed;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    return mix32(state) / 4294967296;
  };
}

/** Draw a single light silhouette on a colored backdrop, with deterministic variation. */
export function sampleImage(shape, background, seed = DEFAULT_SEED) {
  if (!SHAPES.includes(shape) || !Object.hasOwn(PALETTE, background)) {
    throw new TypeError('Expected circle or triangle on blue or amber');
  }
  checkSeed(seed);
  const random = randomStream(seed);
  const cx = 32 + (random() - 0.5) * 11;
  const cy = 32 + (random() - 0.5) * 11;
  const radius = 13 + random() * 7;
  const radiusX = radius * (0.92 + random() * 0.16);
  const tilt = (random() - 0.5) * 0.64;
  const cos = Math.cos(tilt);
  const sin = Math.sin(tilt);
  const tint = (random() - 0.5) * 26;
  const ink = [246, 248, 241].map(channel => channel - random() * 7);
  const bg = PALETTE[background].map(channel => channel + tint + (random() - 0.5) * 12);
  const data = new Uint8ClampedArray(SIZE * SIZE * 4);

  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const dx = x + 0.5 - cx;
      const dy = y + 0.5 - cy;
      const u = (dx * cos + dy * sin) / radiusX;
      const v = (dy * cos - dx * sin) / radius;
      // The triangle edges run from (0,-1) to (+/-1,0.86).
      const distance = shape === 'circle'
        ? (Math.sqrt(u * u + v * v) - 1) * radius
        : Math.max(v - 0.86, (1.86 * Math.abs(u) - v - 1) / 2.11) * radius;
      const opacity = Math.max(0, Math.min(1, 0.5 - distance));
      const shade = (x + y - SIZE) * 0.05 + (random() - 0.5) * 3;
      const pixel = (y * SIZE + x) * 4;
      for (let channel = 0; channel < 3; channel++) {
        data[pixel + channel] = (1 - opacity) * (bg[channel] + shade) + opacity * ink[channel];
      }
      data[pixel + 3] = 255;
    }
  }
  return { width: SIZE, height: SIZE, data };
}

/** Extract two measured features, ignoring all extra image properties or scene metadata. */
export function extractFeatures({ width, height, data }) {
  if (width !== SIZE || height !== SIZE || data?.length !== width * height * 4) {
    throw new TypeError('Expected a 64 by 64 RGBA image');
  }
  const border = [0, 0, 0];
  for (const pixel of [0, width - 1, (height - 1) * width, width * height - 1]) {
    for (let c = 0; c < 3; c++) border[c] += data[4 * pixel + c] / 4;
  }
  let xMin = width, xMax = -1, yMin = height, yMax = -1, area = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pixel = 4 * (y * width + x);
      const r = data[pixel] - border[0];
      const g = data[pixel + 1] - border[1];
      const b = data[pixel + 2] - border[2];
      if (r * r + g * g + b * b > 85 * 85) {
        area++;
        xMin = Math.min(xMin, x);
        xMax = Math.max(xMax, x);
        yMin = Math.min(yMin, y);
        yMax = Math.max(yMax, y);
      }
    }
  }
  const boxArea = (xMax - xMin + 1) * (yMax - yMin + 1);
  return { backgroundTone: (border[0] - border[2]) / 255, silhouetteFill: area ? area / boxArea : 0 };
}

// Use 65% box coverage as the fixed origin for this continuous feature.
// Feature magnitudes are deliberately left in native units to make shortcuts observable.
function logit(model, features) {
  return model.intercept + model.weights.backgroundTone * features.backgroundTone
    + model.weights.silhouetteFill * (features.silhouetteFill - 0.65);
}

function classify(model, features) {
  const triangle = 1 / (1 + Math.exp(-logit(model, features)));
  const probabilities = { triangle, circle: 1 - triangle };
  const label = triangle > 0.5 ? 'triangle' : 'circle';
  return { label, confidence: probabilities[label], probabilities };
}

export function predict(model, image) {
  return classify(model, extractFeatures(image));
}

function fit(rows) {
  const model = { intercept: 0, weights: { backgroundTone: 0, silhouetteFill: 0 } };
  const rate = 1.5;
  const penalty = 0.005;
  for (let epoch = 0; epoch < 800; epoch++) {
    let biasGradient = 0, toneGradient = 0, fillGradient = 0;
    for (const { features, target } of rows) {
      const probability = 1 / (1 + Math.exp(-logit(model, features)));
      const error = probability - target;
      biasGradient += error;
      toneGradient += error * features.backgroundTone;
      fillGradient += error * (features.silhouetteFill - 0.65);
    }
    const { weights } = model;
    model.intercept -= rate * biasGradient / rows.length;
    weights.backgroundTone -= rate * (toneGradient / rows.length + penalty * weights.backgroundTone);
    weights.silhouetteFill -= rate * (fillGradient / rows.length + penalty * weights.silhouetteFill);
  }
  return model;
}

function backgroundFor(shape, flipped) {
  const blue = (shape === 'circle') !== flipped;
  return blue ? 'blue' : 'amber';
}

function scene(seed, index, flipped) {
  const shape = SHAPES[index % 2];
  return { shape, background: backgroundFor(shape, flipped), seed: mix32((seed + index) >>> 0) };
}

function measure({ shape, background, seed }) {
  return extractFeatures(sampleImage(shape, background, seed));
}

function score(rows) {
  const correct = rows.reduce((sum, row) => sum + Number(row.correct), 0);
  return { correct, total: rows.length, accuracy: correct / rows.length };
}

/** Expose the scene manifests for reproducible split and class-balance audits. */
export function experimentSplit({ counterexamples = 0, seed = DEFAULT_SEED } = {}) {
  checkSeed(seed);
  if (!Number.isInteger(counterexamples) || counterexamples < 0 || counterexamples > BASE_COUNT) {
    throw new RangeError('counterexamples must be an integer from 0 through 64');
  }
  // Mix adjacent master seeds while preserving the default lesson's reference sequence.
  const offset = mix32(seed ^ DEFAULT_SEED) + DEFAULT_SEED;
  const train = Array.from({ length: BASE_COUNT + counterexamples }, (_, i) => scene(offset, i, i >= BASE_COUNT));
  const testScene = (i, flipped) => scene(offset, 2 * BASE_COUNT + i, flipped);
  return {
    train,
    aligned: Array.from({ length: TEST_COUNT }, (_, i) => testScene(i, false)),
    flipped: Array.from({ length: TEST_COUNT }, (_, i) => testScene(i, true)),
  };
}

/** Fit a fresh model, then audit identical held-out scenes under both backdrop assignments. */
export function runExperiment({ counterexamples = 0, seed = DEFAULT_SEED } = {}) {
  const split = experimentSplit({ counterexamples, seed });
  const rows = split.train.map(item => ({
    features: measure(item),
    target: Number(item.shape === 'triangle'),
  }));
  const model = fit(rows);
  const evaluate = item => {
    const { label, confidence } = classify(model, measure(item));
    return { ...item, label, confidence, correct: label === item.shape };
  };
  const examples = { aligned: split.aligned.map(evaluate), flipped: split.flipped.map(evaluate) };
  return {
    model, seed, counterexamples,
    training: { base: BASE_COUNT, added: counterexamples, total: rows.length },
    aligned: score(examples.aligned), flipped: score(examples.flipped), examples,
  };
}
