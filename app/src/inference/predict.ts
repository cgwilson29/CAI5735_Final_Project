import { base64ToBytes, f16ToFloat32, sigmoid, standardize } from './math'
import type { ModelBundle, Predictor } from './types'

/**
 * In-browser inference for the five exported models.
 *
 * Each function mirrors the Python parity reference (app/scripts/export_models.py,
 * `eval_model`) 1:1 — same z dtype per family, same accumulation order, same
 * stable tie-breaks — so browser predictions reproduce sklearn's held-out
 * numbers (see app/tests/parity_expected.json + `npm run parity`).
 */

/** Walk a canonical tree from the root to its leaf. */
function walkLeaf(
  feature: number[],
  threshold: number[],
  left: number[],
  right: number[],
  z: ArrayLike<number>,
): number {
  let i = 0
  while (feature[i] !== -2) {
    const f = feature[i]
    i = z[f] <= threshold[i] ? left[i] : right[i]
  }
  return i
}

/** P(1) via the logistic family: sigmoid(coef . z64 + intercept). */
export function probLogistic(m: ModelBundle, x: number[]): number {
  const [z64] = standardize(x, m.scaler)
  const { coef, intercept } = m.logistic!
  let s = intercept[0]
  for (let j = 0; j < coef.length; j++) s += coef[j] * z64[j]
  return sigmoid(s)
}

/** P(1) via one classification tree, on the f32 z (sklearn's upcast path). */
export function probTree(m: ModelBundle, x: number[]): number {
  const [, z32] = standardize(x, m.scaler)
  const t = m.tree!
  return t.value[walkLeaf(t.feature, t.threshold, t.left, t.right, z32)][1]
}

/** P(1) via the random forest: mean of the 300 tree leaf probabilities. */
export function probForest(m: ModelBundle, x: number[]): number {
  const [, z32] = standardize(x, m.scaler)
  const trees = m.forest!.trees
  let sum = 0
  for (const t of trees) {
    sum += t.value[walkLeaf(t.feature, t.threshold, t.left, t.right, z32)][1]
  }
  return sum / trees.length
}

/**
 * P(1) via gradient boosting: sigmoid(base + lr * sum(stage leaf values)),
 * accumulated in stage order over the f32 z — the reference's exact path.
 */
export function probBoost(m: ModelBundle, x: number[]): number {
  const [, z32] = standardize(x, m.scaler)
  const { base, lr, trees } = m.boost!
  let raw = base
  for (const t of trees) {
    raw += lr * t.value[walkLeaf(t.feature, t.threshold, t.left, t.right, z32)]
  }
  return sigmoid(raw)
}

/* ---- KNN: near-full prototype replica ---------------------------------- */

interface KnnArrays {
  coords: Float32Array // row-major (n x 21), decoded from float16
  labels: Int8Array // 0/1 per prototype
}

const knnCache = new Map<ModelBundle, KnnArrays>()

/** Decode the prototype arrays once per bundle (float16 -> f32, lossless). */
function knnArrays(m: ModelBundle): KnnArrays {
  const hit = knnCache.get(m)
  if (hit) return hit
  const knn = m.knn!
  const bytes = base64ToBytes(knn.data)
  const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2)
  const coords = new Float32Array(u16.length)
  f16ToFloat32(u16, coords)
  const lbytes = base64ToBytes(knn.labels)
  const labels = new Int8Array(lbytes.buffer, lbytes.byteOffset, knn.n)
  const out = { coords, labels }
  knnCache.set(m, out)
  return out
}

/**
 * P(1) via brute-force k-NN over the prototype set.
 *
 * Distances accumulate in feature order in f64 (the reference's order). The
 * top-k window is kept SORTED at all times: a replacement evicts the
 * farthest, then reinserts the new value at its sorted position (strict >
 * keeps equal distances lower-index-first). Without the reinsert the tail
 * would go unsorted and corrupt every later comparison — the selected set is
 * then bit-identical to the reference's `np.argsort(kind='stable')[:k]`.
 */
export function probKnn(m: ModelBundle, x: number[]): number {
  const [z64] = standardize(x, m.scaler)
  const knn = m.knn!
  const { coords, labels } = knnArrays(m)
  const n = knn.n
  const d = coords.length / n
  const k = knn.k

  const dists = new Float64Array(k)
  const idxs = new Int32Array(k)
  let size = 0

  for (let i = 0; i < n; i++) {
    const off = i * d
    let s = 0
    for (let j = 0; j < d; j++) {
      const v = coords[off + j] - z64[j]
      s += v * v
    }
    if (size < k) {
      // insert sorted; equal distances go AFTER existing (lower index wins)
      let pos = size
      while (pos > 0 && dists[pos - 1] > s) pos--
      for (let q = size; q > pos; q--) {
        dists[q] = dists[q - 1]
        idxs[q] = idxs[q - 1]
      }
      dists[pos] = s
      idxs[pos] = i
      size++
    } else if (s < dists[k - 1]) {
      // strictly smaller than the farthest: evict it, then reinsert the new
      // value at its sorted position. dists[k-1] is the farthest used for
      // all future comparisons, so the window must stay sorted; the strict >
      // below keeps equal distances lower-index-first, exactly the reference's
      // np.argsort(kind='stable') tie-break.
      let pos = k - 1
      while (pos > 0 && dists[pos - 1] > s) pos--
      for (let q = k - 1; q > pos; q--) {
        dists[q] = dists[q - 1]
        idxs[q] = idxs[q - 1]
      }
      dists[pos] = s
      idxs[pos] = i
    }
  }

  let votes = 0
  for (let q = 0; q < size; q++) votes += labels[idxs[q]]
  return votes / size
}

/**
 * Dispatch a raw respondent vector (FEATURES order) through one bundle.
 */
export const predict: Predictor = (m, x) => {
  if (m.logistic) return probLogistic(m, x)
  if (m.tree) return probTree(m, x)
  if (m.forest) return probForest(m, x)
  if (m.boost) return probBoost(m, x)
  if (m.knn) return probKnn(m, x)
  throw new Error(`model bundle ${m.id} has no payload`)
}

/** Class decision exactly as the notebook: predict when P(1) >= threshold. */
export function verdict(prob: number, threshold: number): 0 | 1 {
  return prob >= threshold ? 1 : 0
}
