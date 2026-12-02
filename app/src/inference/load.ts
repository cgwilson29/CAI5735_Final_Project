import { MODEL_IDS } from './types'
import type { ModelId, ModelBundle } from './types'

const cache = new Map<ModelId, Promise<ModelBundle>>()

/**
 * Lazy-load one model bundle from app/public/models/.
 * (KNN's 11 MB prototype blob is only fetched when a consumer actually asks
 * for the knn bundle — the app's other models load in a fraction of that.)
 */
export function loadModel(id: ModelId): Promise<ModelBundle> {
  let p = cache.get(id)
  if (!p) {
    p = fetch(`${import.meta.env.BASE_URL}models/${id}.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`loading model ${id} failed: HTTP ${r.status}`)
        return r.json() as Promise<ModelBundle>
      })
      .catch((err) => {
        cache.delete(id)
        throw err
      })
    cache.set(id, p)
  }
  return p
}

/** Load all five bundles in parallel (used by the playground/comparison). */
export function loadAllModels(): Promise<ModelBundle[]> {
  return Promise.all(MODEL_IDS.map((id) => loadModel(id)))
}
