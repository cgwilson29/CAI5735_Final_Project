import { useState } from 'react'

import type { ModelMeta } from '../data/appData'

/**
 * AUROC (or sensitivity / specificity) with 95% bootstrap confidence
 * intervals, as the notebook's CI chart — the honest comparison. A small
 * segmented control switches metric. Rows are ordered best-first so the
 * overlap between the top two models is the visual takeaway.
 */
export type CiMetric = 'auroc' | 'sensitivity' | 'specificity'

const METRIC_LABEL: Record<CiMetric, string> = {
  auroc: 'AUROC',
  sensitivity: 'Sensitivity',
  specificity: 'Specificity',
}

function metricOf(m: ModelMeta, metric: CiMetric): [number, number, number] {
  switch (metric) {
    case 'auroc':
      return [m.auroc, m.auroc_ci[0], m.auroc_ci[1]]
    case 'sensitivity':
      return [m.sensitivity, m.sensitivity_ci[0], m.sensitivity_ci[1]]
    case 'specificity':
      return [m.specificity, m.specificity_ci[0], m.specificity_ci[1]]
  }
}

export default function CiDotPlot({ models }: { models: ModelMeta[] }) {
  const [metric, setMetric] = useState<CiMetric>('auroc')

  // Domain per metric (the notebook's CI chart spans [0.5, 1.0] for AUROC).
  // Specificity zooms in — a 0–1 span would make every CI a hairline at the
  // right edge; the trade-off values are what matter, not the shared floor.
  const lo = metric === 'auroc' ? 0.5 : metric === 'specificity' ? 0.9 : 0
  const hi = 1.0
  const W = 560
  const H = models.length * 44 + 46
  const mL = 150
  const mR = 56
  const iw = W - mL - mR
  const sx = (v: number) => mL + ((v - lo) / (hi - lo)) * iw

  const rows = models
    .map((m) => ({ m, v: metricOf(m, metric) }))
    .sort((a, b) => b.v[0] - a.v[0])

  return (
    <div className="cidot">
      <div className="cidot__controls" role="group" aria-label="Choose the metric">
        {(Object.keys(METRIC_LABEL) as CiMetric[]).map((k) => (
          <button
            key={k}
            type="button"
            className={`seg${metric === k ? ' seg--on' : ''}`}
            aria-pressed={metric === k}
            onClick={() => setMetric(k)}
          >
            {METRIC_LABEL[k]}
          </button>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        role="img"
        aria-label={`${METRIC_LABEL[metric]} with 95% bootstrap confidence intervals for the five models, best first.`}
      >
        <line x1={mL} x2={W - mR} y1={H - 30} y2={H - 30} className="cidot__axis" />
        {[lo, (lo + hi) / 2, hi].map((t) => (
          <g key={t}>
            <line x1={sx(t)} x2={sx(t)} y1={10} y2={H - 30} className="cidot__tick" />
            <text x={sx(t)} y={H - 12} textAnchor="middle" className="cidot__num">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {rows.map(({ m, v }, i) => {
          const y = 22 + i * 44
          return (
            <g key={m.id}>
              <text x={mL - 10} y={y + 4} textAnchor="end" className="cidot__name" fill={m.color}>
                {m.name}
              </text>
              <line x1={sx(v[1])} x2={sx(v[2])} y1={y} y2={y} className="cidot__ci" stroke={m.color} />
              <line x1={sx(v[1])} x2={sx(v[1])} y1={y - 5} y2={y + 5} stroke={m.color} />
              <line x1={sx(v[2])} x2={sx(v[2])} y1={y - 5} y2={y + 5} stroke={m.color} />
              <circle cx={sx(v[0])} cy={y} r={4.5} fill={m.color} />
              <text x={sx(v[2]) + 8} y={y + 4} className="cidot__val">
                {v[0].toFixed(3)}
              </text>
            </g>
          )
        })}
        <text x={mL + iw / 2} y={H - 0} textAnchor="middle" className="cidot__axislabel">
          {METRIC_LABEL[metric]} on the held-out test set (95% bootstrap CI)
        </text>
      </svg>
      <p className="cidot__note">
        The intervals for the top models overlap — the winner's edge is real but modest, and the
        honest reading is that the simple linear model is a defensible alternative when
        explainability matters.
      </p>
    </div>
  )
}
