import { base64ToBytes, f16ToFloat32 } from '../inference/math'
import type { TestProbs } from './appData'

/**
 * Decoded test-probability sample (see `TestProbs`): the class label per row
 * plus each model's predicted P(positive). Decoded lazily, once, and cached —
 * only the collapsed "advanced" charts touch this, so the cost is paid only
 * if the user opens the card.
 */
export interface DecodedProbs {
  n: number
  nPos: number
  y: Uint8Array
  probs: Record<string, Float32Array>
}

const cache = new Map<TestProbs, DecodedProbs>()

export function decodeTestProbs(tp: TestProbs): DecodedProbs {
  const hit = cache.get(tp)
  if (hit) return hit

  const y = base64ToBytes(tp.y)
  const probs: Record<string, Float32Array> = {}
  for (const [id, b64] of Object.entries(tp.probs)) {
    const bytes = base64ToBytes(b64)
    // The f16 blob is 2 bytes/row; the subarray from base64ToBytes starts at
    // byte 0 with even length, so a Uint16Array view is aligned.
    const half = new Uint16Array(bytes.buffer, bytes.byteOffset, tp.n)
    const out = new Float32Array(tp.n)
    f16ToFloat32(half, out)
    probs[id] = out
  }

  const decoded: DecodedProbs = { n: tp.n, nPos: tp.n_pos, y, probs }
  cache.set(tp, decoded)
  return decoded
}
