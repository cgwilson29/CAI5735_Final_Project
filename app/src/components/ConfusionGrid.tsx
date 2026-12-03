import type { CSSProperties } from 'react'

import type { ModelCurves, ModelMeta } from '../data/appData'
import { confusionAt } from '../lib/curves'
import { cssVar, useThemeVersion, withAlpha } from '../lib/theme'

/**
 * Confusion-matrix grid (plan §5.3): one mini heatmap per selected model,
 * re-derived live at the slider's threshold. Counts come from the exported
 * sens/spec curves × the exact test-set class counts, so the grid always
 * agrees with the curves. Correct cells read cool/green; errors read warm.
 */
function fmt(v: number): string {
  return v.toLocaleString('en-US')
}

export default function ConfusionGrid({
  models,
  curves,
  threshold,
  testPos,
  testNeg,
}: {
  models: ModelMeta[]
  curves: Record<string, ModelCurves>
  threshold: number
  testPos: number
  testNeg: number
}) {
  const themeVersion = useThemeVersion() // re-render on swap — colors read at render
  const good = cssVar('--good', '#34d399')
  const bad = cssVar('--risk', '#f97316')

  return (
    <div className="cm" data-theme-version={themeVersion}>
      {models.map((m) => {
        const c = curves[m.id]
        if (!c) return null
        const cm = confusionAt(c, threshold, testPos, testNeg)
        const total = testPos + testNeg
        const cell = (key: 'tp' | 'fn' | 'fp' | 'tn', isGood?: boolean) =>
          ({
            '--cell-bg': withAlpha(isGood ? good : bad, 0.14 + 0.5 * (cm[key] / total)),
          }) as CSSProperties
        return (
          <div className="cm__card" key={m.id} style={{ '--chip-accent': m.color } as CSSProperties}>
            <h4 className="cm__name">{m.name}</h4>
            <table className="cm__table" aria-label={`${m.name} confusion matrix at threshold ${threshold.toFixed(3)}`}>
              <caption className="sr-only">
                {m.name} at threshold {threshold.toFixed(3)}: {fmt(cm.tp)} true positives, {fmt(cm.fn)} false
                negatives, {fmt(cm.fp)} false positives, {fmt(cm.tn)} true negatives.
              </caption>
              <thead>
                <tr>
                  <th scope="col" aria-label="Predicted" />
                  <th scope="col">Predicted −</th>
                  <th scope="col">Predicted +</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Actual −</th>
                  <td style={cell('tn', true)}>
                    <span className="cm__n">{fmt(cm.tn)}</span>
                    <span className="cm__r">{(100 * cm.tn / (cm.tn + cm.fp)).toFixed(0)}%</span>
                  </td>
                  <td style={cell('fp')}>
                    <span className="cm__n">{fmt(cm.fp)}</span>
                    <span className="cm__r">{(100 * cm.fp / (cm.tn + cm.fp)).toFixed(0)}%</span>
                  </td>
                </tr>
                <tr>
                  <th scope="row">Actual +</th>
                  <td style={cell('fn')}>
                    <span className="cm__n">{fmt(cm.fn)}</span>
                    <span className="cm__r">{(100 * cm.fn / (cm.fn + cm.tp)).toFixed(0)}%</span>
                  </td>
                  <td style={cell('tp', true)}>
                    <span className="cm__n">{fmt(cm.tp)}</span>
                    <span className="cm__r">{(100 * cm.tp / (cm.fn + cm.tp)).toFixed(0)}%</span>
                  </td>
                </tr>
              </tbody>
            </table>
            <dl className="cm__stats">
              <div>
                <dt>Acc</dt>
                <dd>{(100 * cm.accuracy).toFixed(1)}%</dd>
              </div>
              <div>
                <dt>Sens</dt>
                <dd>{(100 * cm.sensitivity).toFixed(1)}%</dd>
              </div>
              <div>
                <dt>Spec</dt>
                <dd>{(100 * cm.specificity).toFixed(1)}%</dd>
              </div>
              <div>
                <dt>PPV</dt>
                <dd>{(100 * cm.precision).toFixed(1)}%</dd>
              </div>
            </dl>
          </div>
        )
      })}
      <p className="cm__footnote">
        At a 13.9% base rate the “true negative” cell dominates every grid — which is exactly why
        the honest operating point (the Youden threshold) sits well below 0.50. Cell percentages
        are column rates.
      </p>
    </div>
  )
}
