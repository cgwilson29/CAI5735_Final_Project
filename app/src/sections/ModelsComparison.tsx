import { lazy, Suspense, useEffect, useMemo, useState } from 'react'

import SectionShell from '../components/SectionShell'
import ModelChips from '../components/ModelChips'
import ThresholdSlider from '../components/ThresholdSlider'
import ChartCard, { DataTable } from '../components/ChartCard'
import ConfusionGrid from '../components/ConfusionGrid'
import { loadAppData, type AppData } from '../data/appData'
import { operatingPoint } from '../lib/curves'

// D3-backed signature charts + the advanced card are lazy (plan §12: keep D3
// out of the initial bundle; they sit below the fold anyway).
const RocChart = lazy(() => import('../components/RocChart'))
const SensSpecChart = lazy(() => import('../components/SensSpecChart'))
const AdvancedCharts = lazy(() => import('../components/AdvancedCharts'))

function ChartSkeleton() {
  return <div className="card chartcard__skeleton">Chart loading…</div>
}

/**
 * Models & comparison — the interactive centerpiece (plan §5). Left control
 * rail (model chips + the global threshold slider), right chart canvas:
 * overlaid ROC, the sens/spec signature chart, live confusion grids, and the
 * collapsed advanced card. Anti-clutter: max three cards open at once
 * (oldest collapses), solo by double-click, and the honest selection
 * narrative below.
 */

type CardId = 'roc' | 'sensspec' | 'cm' | 'advanced'
const CARD_DEFS: Array<{ id: CardId; title: string; subtitle: string }> = [
  { id: 'roc', title: 'ROC curves, overlaid', subtitle: 'click a curve to focus it' },
  { id: 'sensspec', title: 'Sensitivity & specificity vs threshold', subtitle: 'the slider moves every model' },
  { id: 'cm', title: 'Confusion matrices at the current threshold', subtitle: 'counts re-derived live' },
  { id: 'advanced', title: 'Advanced: calibration · precision–recall · probability distributions', subtitle: 'from 8,000 held-out rows' },
]

function Pipeline({ data }: { data: AppData }) {
  const ds = data.dataset
  const sp = data.split
  const stages = [
    { t: 'Raw survey', d: `${ds.n.toLocaleString('en-US')} BRFSS 2015 adults` },
    { t: 'Select predictors', d: `${ds.n_variables - 2} features · ID excluded · 0 missing` },
    { t: 'Stratified split', d: `${ds.n_train.toLocaleString('en-US')} train / ${ds.n_test.toLocaleString('en-US')} test · seed ${sp.seed}` },
    { t: 'Five pipelines', d: 'StandardScaler → ' + data.models.map((m) => m.name).join(' · ') },
    { t: 'Held-out evaluation', d: 'confusion · sens/spec · ROC + AUROC + bootstrap CIs' },
  ]
  return (
    <ol className="pipeline" aria-label="Analysis process">
      {stages.map((s, i) => (
        <li key={s.t} className="pipeline__stage">
          <span className="pipeline__n">{i + 1}</span>
          <span className="pipeline__t">{s.t}</span>
          <span className="pipeline__d">{s.d}</span>
        </li>
      ))}
    </ol>
  )
}

export default function ModelsComparison() {
  const [data, setData] = useState<AppData | null>(null)
  useEffect(() => {
    let on = true
    loadAppData()
      .then((d) => on && setData(d))
      .catch(() => on && setData(null))
    return () => {
      on = false
    }
  }, [])

  const allIds = useMemo(() => (data ? data.models.map((m) => m.id) : []), [data])
  const [selected, setSelected] = useState<Set<string> | null>(null)
  const [solo, setSolo] = useState<string | null>(null)
  const [threshold, setThreshold] = useState(0.14)
  const [focus, setFocus] = useState<string | null>(null)
  const [open, setOpen] = useState<Set<CardId>>(new Set(['roc', 'sensspec', 'cm']))
  const [openOrder, setOpenOrder] = useState<CardId[]>(['roc', 'sensspec', 'cm'])

  const sel = useMemo(
    () => (selected ?? (allIds.length ? new Set(allIds) : new Set<string>())),
    [selected, allIds],
  )
  const selModels = useMemo(
    () => (data ? data.models.filter((m) => sel.has(m.id)) : []),
    [data, sel],
  )
  const winner = data?.models.find((m) => m.name === data.winner)
  const youden = winner?.youden.threshold ?? 0.14
  const winnerId = winner?.id ?? 'boost'

  const toggleModel = (id: string) => {
    const next = new Set(sel)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    if (next.size === 0) return // never allow an empty canvas
    setSelected(next)
    if (solo && !next.has(solo)) setSolo(null)
  }
  const onSolo = (id: string | null) => {
    setSolo(id)
    if (id) setSelected(new Set([id]))
  }
  const resetView = () => {
    setSelected(new Set(allIds))
    setSolo(null)
    setFocus(null)
    setThreshold(youden)
    setOpen(new Set(['roc', 'sensspec', 'cm']))
    setOpenOrder(['roc', 'sensspec', 'cm'])
  }

  const toggleCard = (id: CardId) => {
    setOpen((cur) => {
      const next = new Set(cur)
      if (next.has(id)) {
        next.delete(id)
        setOpenOrder((o) => o.filter((c) => c !== id))
      } else {
        if (next.size >= 3) {
          // max three open: collapse the least recently opened
          const oldest = openOrder[0]
          if (oldest) next.delete(oldest)
        }
        next.add(id)
        setOpenOrder((o) => [...o.filter((c) => c !== id), id])
      }
      return next
    })
  }

  const activeForAdvanced = focus ?? winnerId

  return (
    <SectionShell
      id="models"
      eyebrow="03 · Models & comparison"
      title="Five classifiers, one task — switch them, and see what happens"
      lede="The same honest 80/20 stratified split, five models across four algorithm families. Toggle models on and off, or drag the decision threshold, and every chart answers in real time."
    >
      {data ? (
        <>
          <Pipeline data={data} />

          <div className="cmp">
            <aside className="cmp__rail" aria-label="Comparison controls" id="tour-rail">
              <ModelChips
                models={data.models}
                selected={sel}
                solo={solo}
                winnerName={data.winner}
                onToggle={toggleModel}
                onSolo={onSolo}
              />
              <ThresholdSlider value={threshold} onChange={setThreshold} youden={youden} id="tour-threshold" />
              <button type="button" className="btn btn--ghost btn--sm" onClick={resetView}>
                Reset view
              </button>
            </aside>

            <div className="cmp__canvas">
              {selModels.length === 0 ? (
                <div className="card">
                  <p>Turn a model back on to see the charts.</p>
                </div>
              ) : (
                <>
                  {CARD_DEFS.map((c) => {
                    const isOpen = open.has(c.id)
                    const table =
                      c.id === 'roc' ? (
                        <DataTable
                          caption="ROC summary: area under the curve with bootstrap confidence intervals"
                          head={['Model', 'AUROC', '95% CI']}
                          rows={selModels.map((m) => [m.name, m.auroc.toFixed(3), `[${m.auroc_ci[0].toFixed(3)}, ${m.auroc_ci[1].toFixed(3)}]`])}
                        />
                      ) : c.id === 'sensspec' ? (
                        <DataTable
                          caption={`Sensitivity and specificity at threshold ${threshold.toFixed(3)}`}
                          head={['Model', 'Sensitivity', 'Specificity']}
                          rows={selModels.map((m) => {
                            const op = operatingPoint(data.curves[m.id], threshold)
                            return [m.name, op.sensitivity.toFixed(3), op.specificity.toFixed(3)]
                          })}
                        />
                      ) : null
                    return (
                      <ChartCard
                        key={c.id}
                        id={c.id === 'sensspec' ? 'tour-sensspec' : undefined}
                        title={c.title}
                        subtitle={c.subtitle}
                        open={isOpen}
                        onToggle={() => toggleCard(c.id)}
                        table={table}
                      >
                        {c.id === 'roc' ? (
                          <Suspense
                            fallback={<ChartSkeleton />}
                          >
                            <RocChart
                              models={selModels}
                              curves={data.curves}
                              focus={focus}
                              onFocus={setFocus}
                              winnerId={winnerId}
                              youden={youden}
                            />
                          </Suspense>
                        ) : c.id === 'sensspec' ? (
                          <Suspense
                            fallback={<ChartSkeleton />}
                          >
                            <SensSpecChart
                              models={selModels}
                              curves={data.curves}
                              threshold={threshold}
                              youden={youden}
                              winnerId={winnerId}
                            />
                          </Suspense>
                        ) : c.id === 'cm' ? (
                          <ConfusionGrid
                            models={selModels}
                            curves={data.curves}
                            threshold={threshold}
                            testPos={data.split.test_pos}
                            testNeg={data.split.test_neg}
                          />
                        ) : (
                          <Suspense fallback={<div className="card">Loading advanced charts…</div>}>
                            <AdvancedCharts
                              data={data}
                              models={selModels.length ? selModels : data.models}
                              activeId={sel.has(activeForAdvanced) ? activeForAdvanced : winnerId}
                              threshold={threshold}
                            />
                          </Suspense>
                        )}
                      </ChartCard>
                    )
                  })}
                </>
              )}
            </div>
          </div>

          {winner && (
            <div className="card selection">
              <h3 className="card__title">Why {winner.name} wins</h3>
              <p>
                <strong>Best model: {winner.name}.</strong> It has the highest test-set AUROC{' '}
                (<strong>{winner.auroc.toFixed(3)}</strong>; 95% bootstrap CI [ {winner.auroc_ci[0].toFixed(3)},{' '}
                {winner.auroc_ci[1].toFixed(3)} ]), and at the default 0.50 threshold it reaches{' '}
                {winner.accuracy.toFixed(1)}% accuracy, {winner.sensitivity.toFixed(1)}% sensitivity,
                and {winner.specificity.toFixed(1)}% specificity. With{' '}
                {data.dataset.n_train.toLocaleString('en-US')} training rows it can learn the
                non-linear, <em>interactive</em> ways these indicators combine (for example, high BMI
                plus high blood pressure plus poor self-rated health) in a way a single linear
                boundary cannot, and the large sample keeps it from overfitting.
              </p>
              <p>
                The bootstrap confidence intervals for the top two models overlap — the winner's edge
                over the transparent linear model is modest, and where explainability matters more
                than a fraction of a point of AUROC, logistic regression is a defensible alternative.
                We therefore select <strong>{winner.name}</strong> as the default model for a
                screening-style tool, and take it into the threshold analysis in{' '}
                <a href="#results">Results</a>.
              </p>
            </div>
          )}
        </>
      ) : (
        <div className="card">
          <span className="placeholder__title">Loading the canonical run…</span>
        </div>
      )}
    </SectionShell>
  )
}
