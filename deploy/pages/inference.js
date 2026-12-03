const imageSize = 256;
let currentCategory;
let currentSession;

async function getSession(category, ort) {
  if (category !== currentCategory) {
    const previousSession = currentSession;
    currentSession = undefined;
    currentCategory = undefined;
    await previousSession?.release();
    currentSession = await ort.InferenceSession.create(`./models/${category}.onnx`, {
      executionProviders: ["wasm"],
    });
    currentCategory = category;
  }
  return currentSession;
}

function resizeWeights(length, size) {
  const scale = length / size;
  const radius = Math.max(1, scale);

  return Array.from({ length: size }, (_, index) => {
    const center = (index + 0.5) * scale - 0.5;
    const first = Math.max(0, Math.ceil(center - radius));
    const last = Math.min(length - 1, Math.floor(center + radius));
    const weights = Array.from({ length: last - first + 1 }, (_, offset) => (
      Math.max(0, 1 - Math.abs(first + offset - center) / radius)
    ));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return { first, weights: weights.map(weight => weight / total) };
  });
}

// Match the model's antialiased bilinear RGB resize and NCHW input layout.
export function resizeToTensor(pixels, width, height, size = imageSize) {
  const horizontalWeights = resizeWeights(width, size);
  const verticalWeights = resizeWeights(height, size);
  const intermediate = new Float32Array(height * size * 3);
  const tensor = new Float32Array(3 * size * size);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < size; x++) {
      const { first, weights } = horizontalWeights[x];
      for (let channel = 0; channel < 3; channel++) {
        let value = 0;
        for (let i = 0; i < weights.length; i++) {
          value += pixels[(y * width + first + i) * 4 + channel] / 255 * weights[i];
        }
        intermediate[(y * size + x) * 3 + channel] = value;
      }
    }
  }

  for (let y = 0; y < size; y++) {
    const { first, weights } = verticalWeights[y];
    for (let x = 0; x < size; x++) {
      for (let channel = 0; channel < 3; channel++) {
        let value = 0;
        for (let i = 0; i < weights.length; i++) {
          value += intermediate[((first + i) * size + x) * 3 + channel] * weights[i];
        }
        tensor[(channel * size + y) * size + x] = value;
      }
    }
  }

  return tensor;
}

const clamp = value => Math.min(1, Math.max(0, value));

function makeHeatmap(imageCanvas, anomalyMap) {
  const mapCanvas = document.createElement("canvas");
  mapCanvas.width = anomalyMap.dims.at(-1);
  mapCanvas.height = anomalyMap.dims.at(-2);
  const context = mapCanvas.getContext("2d");
  const overlay = context.createImageData(mapCanvas.width, mapCanvas.height);
  const scores = anomalyMap.data;
  const sorted = scores.filter(Number.isFinite).sort();
  let lower = sorted[Math.floor(sorted.length * 0.01)];
  let upper = sorted[Math.floor(sorted.length * 0.99)];

  if (lower >= upper) {
    lower = sorted[0];
    upper = sorted.at(-1);
  }

  for (let i = 0; i < scores.length; i++) {
    const score = Number.isFinite(scores[i]) && upper > lower
      ? clamp((scores[i] - lower) / (upper - lower))
      : 0;
    overlay.data[i * 4] = 255 * clamp(1.5 - Math.abs(4 * score - 3));
    overlay.data[i * 4 + 1] = 255 * clamp(1.5 - Math.abs(4 * score - 2));
    overlay.data[i * 4 + 2] = 255 * clamp(1.5 - Math.abs(4 * score - 1));
    overlay.data[i * 4 + 3] = 255;
  }

  context.putImageData(overlay, 0, 0);
  const output = document.createElement("canvas");
  const scale = Math.min(1, 960 / Math.max(imageCanvas.width, imageCanvas.height));
  output.width = Math.max(1, Math.round(imageCanvas.width * scale));
  output.height = Math.max(1, Math.round(imageCanvas.height * scale));
  const result = output.getContext("2d");
  result.drawImage(imageCanvas, 0, 0, output.width, output.height);
  if (sorted.length) {
    result.globalAlpha = 0.55;
    result.drawImage(mapCanvas, 0, 0, output.width, output.height);
  }
  return output.toDataURL("image/png").split(",")[1];
}

export async function inspect(category, file, threshold) {
  if (file.size > 16 * 1024 * 1024) throw new Error("Choose an image smaller than 16 MB.");
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  try {
    if (bitmap.width > 4096 || bitmap.height > 4096 || bitmap.width * bitmap.height > 8_000_000) {
      throw new Error("Choose an image under 8 megapixels and 4096 pixels per side.");
    }
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    canvas.getContext("2d").drawImage(bitmap, 0, 0);
  } finally {
    bitmap.close();
  }

  const ort = await import("./vendor/ort.wasm.min.mjs");
  ort.env.wasm.numThreads = 1;
  const session = await getSession(category, ort);
  const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
  const tensor = new ort.Tensor("float32", resizeToTensor(pixels, canvas.width, canvas.height), [1, 3, imageSize, imageSize]);
  const { score, anomaly_map } = await session.run({ image: tensor });
  const value = Number(score.data[0]);
  return {
    category,
    score: Number(value.toFixed(4)),
    threshold,
    is_defect: value >= threshold,
    heatmap: makeHeatmap(canvas, anomaly_map),
  };
}
