import type { ModelCurves } from '../data/appData'

/**
 * Interpolated operating points for the app-data sens/spec curves.
 *
 * The export stores 99 points on a fixed 0.01 threshold grid (0.01–0.99);
 * the UI slider runs at 0.001 resolution, so values off-grid are linearly
 * interpolated between the two bracketing points.
 */

export interface OperatingPoint {
  sensitivity: number
  specificity: number
}

/** Linear interpolation of one curve at threshold t. */
export function curveAt(
  thresholds: number[],
  values: number[],
  t: number,
): number {
  if (t <= thresholds[0]) return values[0]
  const last = thresholds.length - 1
  if (t >= thresholds[last]) return values[last]
  // thresholds are strictly increasing on the 0.01 grid → bisect.
  let lo = 0
  let hi = last
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (thresholds[mid] <= t) lo = mid
    else hi = mid
  }
  const span = thresholds[hi] - thresholds[lo]
  const f = span > 0 ? (t - thresholds[lo]) / span : 0
  return values[lo] + (values[hi] - values[lo]) * f
}

/** Sensitivity + specificity for a model at threshold t. */
export function operatingPoint(
  curve: ModelCurves,
  t: number,
): OperatingPoint {
  return {
    sensitivity: curveAt(curve.thresholds, curve.sensitivity, t),
    specificity: curveAt(curve.thresholds, curve.specificity, t),
  }
}

/**
 * Confusion counts at threshold t, derived from the curve interpolation and
 * the exact test-set class counts (50,736 rows; 7,069 / 43,667).
 */
export interface Confusion {
  tp: number
  fn: number
  fp: number
  tn: number
  accuracy: number
  precision: number
  sensitivity: number
  specificity: number
}

export function confusionAt(
  curve: ModelCurves,
  t: number,
  testPos: number,
  testNeg: number,
): Confusion {
  const { sensitivity, specificity } = operatingPoint(curve, t)
  const tp = Math.round(sensitivity * testPos)
  const fn = testPos - tp
  const fp = Math.round((1 - specificity) * testNeg)
  const tn = testNeg - fp
  const total = testPos + testNeg
  return {
    tp,
    fn,
    fp,
    tn,
    accuracy: (tp + tn) / total,
    precision: tp + fp > 0 ? tp / (tp + fp) : 0,
    sensitivity,
    specificity,
  }
}
