import * as ort from "onnxruntime-web/wasm";
import sharp from "sharp";
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  extractTiles,
  probsToPlacement,
  recognizeGray,
  resolveOrientation,
} from "./vision/fenshot-node.mjs";

const require = createRequire(import.meta.url);
const wasmDirectory = path.dirname(require.resolve("onnxruntime-web/wasm"));
ort.env.wasm.wasmPaths = {
  mjs: pathToFileURL(path.join(wasmDirectory, "ort-wasm-simd-threaded.mjs")).href,
  wasm: pathToFileURL(path.join(wasmDirectory, "ort-wasm-simd-threaded.wasm")).href,
};
ort.env.wasm.numThreads = 1;

function imageToGray(data, width, height, channels) {
  const gray = new Float32Array(width * height);
  const overlayMask = new Uint8Array(width * height);
  const overlayPixels = [];

  for (let i = 0; i < gray.length; i++) {
    const offset = i * channels;
    const red = data[offset];
    const green = data[offset + 1];
    const blue = data[offset + 2];
    gray[i] = 0.299 * red + 0.587 * green + 0.114 * blue;

    // Chess review arrows and move markers use saturated colors that do not
    // occur in the usual board or piece palettes. Mask them only on a retry,
    // after the unmodified screenshot has failed the recognizer's confidence
    // check.
    const yellow = red > 150 && green > 95 && blue < 145 && red - blue > 65 && green - blue > 35;
    const greenMark = green > 140 && green - red > 50 && green - blue > 30;
    const blueMark = blue > 140 && blue - red > 50 && blue - green > 30;
    const redMark = red > 165 && red - green > 60 && red - blue > 50;
    if (yellow || greenMark || blueMark || redMark) {
      overlayMask[i] = 1;
      overlayPixels.push(i);
    }
  }

  const original = gray.slice();
  // Fill each masked pixel from the median of its nearest unmasked neighbors.
  // Repeated passes carry colors inward across thicker marker icons while
  // retaining the underlying board/piece pattern around thin arrows.
  let remaining = overlayPixels.length;
  for (let pass = 0; pass < 32 && remaining > 0; pass++) {
    const filled = [];
    for (const index of overlayPixels) {
      if (!overlayMask[index]) continue;
      const x = index % width;
      const y = Math.floor(index / width);
      const neighbors = [];
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          const neighbor = ny * width + nx;
          if (!overlayMask[neighbor]) neighbors.push(gray[neighbor]);
        }
      }
      if (neighbors.length) {
        neighbors.sort((a, b) => a - b);
        filled.push([index, neighbors[Math.floor(neighbors.length / 2)]]);
      }
    }
    if (!filled.length) break;
    for (const [index, value] of filled) {
      gray[index] = value;
      overlayMask[index] = 0;
      remaining--;
    }
  }

  return { data: gray, original, maskedPixels: overlayPixels.length };
}

async function main() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const input = Buffer.concat(chunks);
  if (!input.length) throw new Error("No image data was provided");

  const { data, info } = await sharp(input, { limitInputPixels: 36_000_000 })
    .rotate()
    .resize({ width: 1600, height: 1600, fit: "inside", withoutEnlargement: true })
    .toColourspace("srgb")
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const rawGray = imageToGray(data, info.width, info.height, info.channels);
  const makeGrayImage = (pixels) => ({ data: pixels, width: info.width, height: info.height });
  const modelPath = fileURLToPath(new URL("./vision/models/chess-tiles-v2.onnx", import.meta.url));
  const modelData = new Uint8Array(await readFile(modelPath));
  const session = await ort.InferenceSession.create(modelData, { executionProviders: ["wasm"] });

  try {
    const classify = async (gray, corners) => {
      const tiles = extractTiles(gray, corners);
      const output = await session.run({
        tiles: new ort.Tensor("float32", tiles, [64, 1024]),
      });
      return probsToPlacement(output.probs.data);
    };

    let scan = await recognizeGray(makeGrayImage(rawGray.original), (corners) =>
      classify(makeGrayImage(rawGray.original), corners),
    );
    if ((!scan || !scan.reliable || !scan.plausible) && rawGray.maskedPixels > 0) {
      const retry = await recognizeGray(makeGrayImage(rawGray.data), (corners) =>
        classify(makeGrayImage(rawGray.data), corners),
      );
      if (retry?.reliable && retry.plausible) scan = retry;
    }

    if (!scan || !scan.plausible) throw new Error("I couldn't find one king per side in that image");
    if (!scan.reliable) throw new Error("The board read is uncertain. Please send a clearer, closer screenshot");

    const oriented = resolveOrientation(scan.placement);
    process.stdout.write(JSON.stringify({ placement: oriented.placement, confidence: scan.minConfidence }));
  } finally {
    await session.release();
  }
}

main().catch((error) => {
  const message = error instanceof Error ? error.message : String(error);
  process.stderr.write(`${message}\n`);
  process.exitCode = 1;
});
