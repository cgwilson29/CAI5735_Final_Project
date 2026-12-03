/**
 * Numeric primitives for the inference layer.
 *
 * Dtype discipline (mirrors the Python parity reference exactly):
 * - `standardize` returns z in float64 (logistic + KNN use it — sklearn 1.9
 *   keeps these families in float64) and float32 (tree/forest/boost use it —
 *   sklearn upcasts their inputs to float32 internally).
 * - KNN prototypes are stored as float16; f16 values are exactly
 *   representable in f32 and f64, so decoding to Float32Array and computing
 *   in f64 reproduces the reference's coordinates bit-for-bit.
 */

export function sigmoid(z: number): number {
  // Numerically stable.
  if (z >= 0) return 1 / (1 + Math.exp(-z))
  const e = Math.exp(z)
  return e / (1 + e)
}

/** (x - mean) / scale, feature-wise. Returns [f64, f32] views. */
export function standardize(
  x: ArrayLike<number>,
  scaler: { mean: number[]; scale: number[] },
): [Float64Array, Float32Array] {
  const n = x.length
  const z64 = new Float64Array(n)
  const z32 = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const v = (x[i] - scaler.mean[i]) / scaler.scale[i]
    z64[i] = v
    z32[i] = v // f32 rounding — same as the reference's .astype(float32)
  }
  return [z64, z32]
}

/** base64 -> bytes, chunked (the 11 MB KNN blob exceeds single-call comfort zones). */
export function base64ToBytes(b64: string): Uint8Array {
  const CHUNK = 0x8000
  const out = new Uint8Array(b64.length * 0.75 | 0)
  let i = 0
  let o = 0
  while (i < b64.length) {
    const slice = b64.slice(i, i + CHUNK)
    const bin = atob(slice)
    for (let j = 0; j < bin.length; j++) out[o + j] = bin.charCodeAt(j)
    o += bin.length
    i += CHUNK
  }
  // `o` is the exact decoded byte count: atob emits no bytes for '='
  // padding, so a padded final group contributes fewer than 3 bytes. (The
  // `(length*3)/4` heuristic only holds for unpadded input — e.g. the 400,000
  // byte cloud blob, which is 3k+1 and carries one '=' of padding.)
  return out.subarray(0, o)
}

/**
 * IEEE half (binary16) -> single (binary32), element-wise, in place.
 * Covers subnormals/inf/nan so the decoder is total.
 */
export function f16ToFloat32(src: Uint16Array, out: Float32Array, offset = 0): void {
  for (let i = 0; i < src.length; i++) {
    const x = src[i]
    const sign = x & 0x8000 ? -1 : 1
    const e = (x & 0x7c00) >> 10
    const m = x & 0x03ff
    let v: number
    if (e === 0) {
      v = m * Math.pow(2, -24) // subnormal: m * 2^-14 * 2^-10
    } else if (e === 31) {
      v = m ? NaN : sign === -1 ? -Infinity : Infinity
    } else {
      v = Math.pow(2, e - 15) * (1 + m / 1024)
    }
    out[offset + i] = v * sign
  }
}
