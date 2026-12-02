/**
 * Exported model artifacts (app/public/models/*.json).
 *
 * Every bundle carries the shared StandardScaler (fit on the full 202,944-row
 * training split, seed 42 — identical across all five pipelines) plus the
 * family-specific payload. Leaf convention for trees: feature = -2,
 * left = right = -1 (explicit child pointers — sklearn >= 1.9 no longer lays
 * nodes out in binary-heap order).
 */

export type ModelId = 'logistic' | 'tree' | 'forest' | 'boost' | 'knn'

export const MODEL_IDS: ModelId[] = ['logistic', 'tree', 'forest', 'boost', 'knn']

export interface ScalerParams {
  mean: number[]
  scale: number[]
}

/** One sklearn tree, canonical form (classification: value = [P(0), P(1)]). */
export interface TreeJson {
  feature: number[]
  threshold: number[]
  left: number[]
  right: number[]
  value: number[][]
}

/** Regression tree (GBT stages): value[i] is the leaf scalar (internal values unused). */
export interface RegTreeJson {
  feature: number[]
  threshold: number[]
  left: number[]
  right: number[]
  value: number[]
}

export interface LogisticPayload {
  coef: number[]
  intercept: number[]
}

export interface ForestPayload {
  trees: TreeJson[]
}

export interface BoostPayload {
  /** Raw-score intercept (empirically derived; sklearn >= 1.9 hides it). */
  base: number
  lr: number
  trees: RegTreeJson[]
}

export interface KnnPayload {
  k: number
  n: number
  /** 'float16' — the exact bytes the reference operates on. */
  dtype: 'float16'
  /** base64, row-major (n x 21), standardized coordinates. */
  data: string
  /** base64 int8, 0/1 class of each prototype. */
  labels: string
  coverage: number
  n_train: number
}

export interface ModelBundle {
  id: ModelId
  name: string
  family: string
  params: string
  scaler: ScalerParams
  logistic?: LogisticPayload
  tree?: TreeJson
  forest?: ForestPayload
  boost?: BoostPayload
  knn?: KnnPayload
}

/** P(class 1) for one raw (unscaled) respondent vector, in FEATURES order. */
export type Predictor = (model: ModelBundle, x: number[]) => number
