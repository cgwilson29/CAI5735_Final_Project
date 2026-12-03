import { useEffect, useMemo, useRef, useState } from 'react'

import type { AppData, FeatureMeta } from '../data/appData'
import { useThemeVersion } from '../lib/theme'

/**
 * Interactive feature explorer (plan §4.3): all 21 predictors with their
 * point-biserial correlation with the outcome, grouped by role. Hover,
 * click, or focus a row — or a bar — to select that feature; the bar chart
 * (chart.js, lazy-loaded on first visibility) and the detail card follow.
 */

const ROLE_ORDER = ['condition', 'lifestyle', 'access', 'demographic'] as const

const ROLE_LABEL: Record<FeatureMeta['role'], string> = {
  condition: 'Conditions & health status',
  lifestyle: 'Lifestyle',
  access: 'Health-care access',
  demographic: 'Demographics',
}

function cssVar(name: string, fallback: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback
}

function hexToRgba(hex: string, alpha: number): string {
  let h = hex.replace('#', '')
  if (h.length === 3) h = h.split('').map((c) => c + c).join('')
  const v = parseInt(h, 16)
  return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${alpha})`
}

function corrText(corr: number): string {
  const mag = Math.abs(corr)
  const sign = corr >= 0 ? '+' : ''
  const dir = corr >= 0
    ? 'higher values are associated with the positive class'
    : 'lower values are associated with the positive class'
  if (mag < 0.03) return `r = ${sign}${corr.toFixed(3)} — no meaningful linear association`
  const strength = mag > 0.1 ? 'a fairly strong' : mag > 0.05 ? 'a moderate' : 'a weak'
  return `r = ${sign}${corr.toFixed(3)} — ${strength} association: ${dir}`
}

type ChartJsModule = typeof import('chart.js')
type ChartInstance = import('chart.js').Chart

export default function FeatureExplorer({ data }: { data: AppData }) {
  const features = data.features
  // Chart order: strongest |correlation| first.
  const sorted = useMemo(
    () =>
      features
        .map((f, i) => ({ f, i }))
        .sort((a, b) => Math.abs(b.f.corr) - Math.abs(a.f.corr)),
    [features],
  )
  const defaultSel = sorted.length ? sorted[0].i : 0
  const themeVersion = useThemeVersion()
  const [sel, setSel] = useState<number | null>(null)
  const selIdx = sel ?? defaultSel
  const selF = features[selIdx]

  // chart.js is lazy-loaded the first time the card approaches the viewport
  // (perf budget §12): the list + detail card work without it.
  const [lib, setLib] = useState<ChartJsModule | null>(null)
  const cardRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const chartRef = useRef<ChartInstance | null>(null)

  useEffect(() => {
    const el = cardRef.current
    if (!el) return
    let cancelled = false
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          io.disconnect()
          void import('chart.js')
            .then((m) => {
              if (!cancelled) setLib(m)
            })
            .catch(() => {
              /* chart is a bonus channel; the list carries the data */
            })
        }
      },
      { rootMargin: '400px' },
    )
    io.observe(el)
    return () => {
      cancelled = true
      io.disconnect()
    }
  }, [])

  // Create the chart once the library arrives (deps: lib only).
  useEffect(() => {
    if (!lib || !canvasRef.current) return
    const { Chart, BarController, BarElement, CategoryScale, LinearScale, Tooltip } = lib
    Chart.register(BarController, BarElement, CategoryScale, LinearScale, Tooltip)

    const xMax = Math.max(0.2, ...sorted.map((k) => Math.abs(k.f.corr))) * 1.35
    chartRef.current = new Chart(canvasRef.current, {
      type: 'bar',
      data: {
        labels: sorted.map((k) => k.f.name),
        datasets: [
          {
            data: sorted.map((k) => k.f.corr),
            backgroundColor: sorted.map(() => hexToRgba(cssVar('--risk', '#f97316'), 0.42)),
            borderWidth: 0,
            barPercentage: 0.74,
            categoryPercentage: 0.94,
            borderRadius: 3,
          },
        ],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 420, easing: 'easeOutQuart' },
        scales: {
          x: {
            min: -xMax,
            max: xMax,
            grid: { color: cssVar('--border', 'rgba(148, 163, 184, 0.16)') },
            ticks: {
              color: cssVar('--text-faint', '#6d7896'),
              maxTicksLimit: 6,
              font: { size: 11 },
            },
          },
          y: {
            grid: { display: false },
            ticks: { color: cssVar('--text-dim', '#a7b1c9'), font: { size: 11.5 } },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const v = sorted[ctx.dataIndex].f.corr
                return ` r = ${v >= 0 ? '+' : ''}${v.toFixed(3)}`
              },
            },
          },
        },
        onHover: (_e, actives) => {
          if (!actives.length) return
          const i = sorted[actives[0].index].i
          setSel((cur) => (cur === i ? cur : i))
        },
      },
    })
    return () => {
      chartRef.current?.destroy()
      chartRef.current = null
    }
  }, [lib, sorted, themeVersion])

  // Selection → highlight (deps: selIdx). Runs after the chart exists.
  useEffect(() => {
    const chart = chartRef.current
    if (!chart) return
    const ds = chart.data.datasets[0]
    ds.backgroundColor = sorted.map((k) => {
      const a = k.i === selIdx ? 0.95 : 0.4
      return k.f.corr >= 0 ? hexToRgba(cssVar('--risk', '#f97316'), a) : hexToRgba(cssVar('--safe', '#38bdf8'), a)
    })
    chart.update('none')
  }, [lib, selIdx, sorted, themeVersion])

  const groups = useMemo(() => {
    const map = new Map<FeatureMeta['role'], FeatureMeta[]>()
    for (const role of ROLE_ORDER) map.set(role, [])
    features.forEach((f) => map.get(f.role)?.push(f))
    return ROLE_ORDER.map((role) => ({ role, rows: map.get(role) ?? [] }))
  }, [features])

  const maxAbsCorr = Math.max(...features.map((f) => Math.abs(f.corr)))

  return (
    <div className="card explorer" id="tour-explorer" ref={cardRef}>
      <div className="explorer__head">
        <h3 className="card__title">The 21 predictors, ranked by association</h3>
        <span className="explorer__hint">
          point-biserial correlation with <code>Diabetes_binary</code> · hover a row or bar
        </span>
      </div>

      <div className="explorer__chartwrap">
        <canvas
          ref={canvasRef}
          role="img"
          aria-label="Horizontal bar chart: correlation of each of the 21 features with the diabetes/prediabetes outcome, ranked strongest first. Positive bars (orange) associate with the outcome; negative bars (blue) associate with its absence."
        />
      </div>

      <div className="explorer__below">
        <div className="explorer__list">
          {groups.map(({ role, rows }) => (
            <div key={role} className="feat-group">
              <div className={`feat-group__label feat-group__label--${role}`}>
                {ROLE_LABEL[role]}
              </div>
              {rows.map((f) => {
                const i = features.indexOf(f)
                const active = i === selIdx
                const pct = (Math.abs(f.corr) / maxAbsCorr) * 100
                return (
                  <button
                    key={f.name}
                    type="button"
                    className={`feat-row${active ? ' is-sel' : ''}`}
                    onMouseEnter={() => setSel(i)}
                    onFocus={() => setSel(i)}
                    onClick={() => setSel(i)}
                    aria-pressed={active}
                  >
                    <span className={`feat-row__dot feat-row__dot--${f.corr >= 0 ? 'pos' : 'neg'}`} aria-hidden="true" />
                    <span className="feat-row__name">{f.name}</span>
                    <span className="feat-row__bar" aria-hidden="true">
                      <span
                        className="feat-row__barfill"
                        style={{
                          width: `${Math.max(3, pct)}%`,
                          background: f.corr >= 0 ? 'var(--risk)' : 'var(--safe)',
                          opacity: active ? 0.95 : 0.5,
                        }}
                      />
                    </span>
                    <span className="feat-row__corr">
                      {f.corr >= 0 ? '+' : ''}
                      {f.corr.toFixed(3)}
                    </span>
                  </button>
                )
              })}
            </div>
          ))}
        </div>

        <div className="card feat-detail" aria-live="polite">
          <div className="feat-detail__head">
            <span className={`chip chip--${selF.role}`}>{ROLE_LABEL[selF.role]}</span>
            <h4 className="feat-detail__name">{selF.name}</h4>
          </div>
          <p className="feat-detail__meaning">{selF.meaning}</p>
          <dl className="feat-detail__stats">
            <div>
              <dt>Scale</dt>
              <dd>{selF.scale}</dd>
            </div>
            <div>
              <dt>Range</dt>
              <dd>
                {selF.min}–{selF.max}
              </dd>
            </div>
            <div>
              <dt>Mean, no diabetes</dt>
              <dd className="feat-detail__val--safe">{selF.mean_no_diabetes.toFixed(3)}</dd>
            </div>
            <div>
              <dt>Mean, diab. / prediab.</dt>
              <dd className="feat-detail__val--risk">{selF.mean_diabetes.toFixed(3)}</dd>
            </div>
          </dl>
          <p className="feat-detail__corr">{corrText(selF.corr)}</p>
        </div>
      </div>
    </div>
  )
}
