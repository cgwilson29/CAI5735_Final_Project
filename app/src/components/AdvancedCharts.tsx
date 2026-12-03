import { useEffect, useMemo, useRef, useState } from 'react'
import * as d3 from 'd3'

import type { AppData, ModelMeta } from '../data/appData'
import { decodeTestProbs } from '../data/testProbs'
import { cssVar, useThemeVersion, withAlpha } from '../lib/theme'

type ChartJsModule = typeof import('chart.js')
type ChartInstance = import('chart.js').Chart

/**
 * "Advanced" card (plan §5.4, collapsed by default): calibration,
 * precision-recall, and predicted-probability distributions, recomputed in
 * the browser from the 8,000-row decimated test sample in app-data.json.
 * Calibration + PR are D3; the histogram is chart.js (lazy-loaded on first
 * visibility, mirroring FeatureExplorer) — the M3 chart.js chunk is reused.
 */
export default function AdvancedCharts({
  data,
  models,
  activeId,
  threshold,
}: {
  data: AppData
  models: ModelMeta[]
  activeId: string
  threshold: number
}) {
  const [lib, setLib] = useState<ChartJsModule | null>(null)
  const hostRef = useRef<HTMLDivElement | null>(null)
  const calibRef = useRef<HTMLDivElement | null>(null)
  const prRef = useRef<HTMLDivElement | null>(null)
  const histCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const chartRef = useRef<ChartInstance | null>(null)
  const [calibSize, setCalibSize] = useState({ w: 0, h: 0 })
  const [prSize, setPrSize] = useState({ w: 0, h: 0 })

  const model = models.find((m) => m.id === activeId) ?? models[0]

  const themeVersion = useThemeVersion()

  // chart.js lazy-loads the first time the (collapsed-by-default) card is
  // opened and scrolled into view.
  useEffect(() => {
    const el = hostRef.current
    if (!el) return
    let cancelled = false
    const io = new IntersectionObserver(
      (entries) => {
        if (!entries.some((e) => e.isIntersecting)) return
        io.disconnect()
        void import('chart.js')
          .then((m) => {
            if (!cancelled) setLib(m)
          })
          .catch(() => {
            /* histogram simply absent; D3 panels still work */
          })
      },
      { rootMargin: '400px' },
    )
    io.observe(el)
    return () => {
      cancelled = true
      io.disconnect()
    }
  }, [])

  // Measure the two D3 panels.
  useEffect(() => {
    const targets: Array<[HTMLElement | null, (s: { w: number; h: number }) => void]> = [
      [calibRef.current, setCalibSize],
      [prRef.current, setPrSize],
    ]
    const ros = targets
      .filter((t): t is [HTMLElement, (s: { w: number; h: number }) => void] => t[0] != null)
      .map(([el, set]) => {
        const measure = () => set({ w: el.clientWidth, h: el.clientHeight })
        measure()
        const ro = new ResizeObserver(measure)
        ro.observe(el)
        return ro
      })
    return () => ros.forEach((ro) => ro.disconnect())
  }, [])

  // ---- derived curves (recomputed only when the active model changes) ----
  const decoded = useMemo(() => decodeTestProbs(data.test_probs), [data.test_probs])
  const fallbackId = data.test_probs.models[0]

  const { calib, pr } = useMemo(() => {
    const p = decoded.probs[model.id] ?? decoded.probs[fallbackId]
    const y = decoded.y
    const n = decoded.n

    // Calibration: ten probability deciles → (predicted, observed, n).
    const BINS = 10
    const bins = Array.from({ length: BINS }, () => ({ sumP: 0, sumY: 0, n: 0 }))
    for (let i = 0; i < n; i++) {
      const b = Math.min(BINS - 1, Math.floor(p[i] * BINS))
      bins[b].sumP += p[i]
      bins[b].sumY += y[i]
      bins[b].n += 1
    }
    const calib = bins
      .filter((b) => b.n > 0)
      .map((b) => [b.sumP / b.n, b.sumY / b.n, b.n] as [number, number, number])

    // Precision-recall: rank by probability, running precision/recall.
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => p[b] - p[a])
    const totalPos = decoded.nPos
    const cps = new Float64Array(n + 1)
    for (let i = 0; i < n; i++) cps[i + 1] = cps[i] + y[order[i]]
    const step = Math.max(1, Math.floor(n / 120))
    const pr: Array<[number, number, number]> = []
    for (let i = step; i < n; i += step) {
      const tp = cps[i]
      pr.push([tp / totalPos, tp / i, p[order[i - 1]]])
    }
    pr.sort((a, b) => b[0] - a[0]) // high recall → low recall
    return { calib, pr }
  }, [decoded, model.id])

  const prPointAt = (t: number): [number, number] | null => {
    if (!pr.length) return null
    let best: [number, number, number] | null = null
    for (const pt of pr) if (pt[2] >= t && (!best || pt[2] < best[2])) best = pt
    if (!best) return null
    const [r, prec] = best
    return [r, prec]
  }

  // ---- calibration panel (D3) ----
  useEffect(() => {
    const el = calibRef.current
    if (!el || !model) return
    const W = Math.max(el.clientWidth, 200)
    const H = el.clientHeight
    if (W < 60 || H < 60) return
    const m = { top: 10, right: 12, bottom: 30, left: 40 }
    const iw = W - m.left - m.right
    const ih = H - m.top - m.bottom
    const dim = cssVar('--text-dim', '#a7b1c9')
    const g = d3
      .select(el)
      .selectAll<SVGSVGElement, unknown>('svg')
      .data([0])
      .join('svg')
      .attr('width', '100%')
      .attr('height', H)
      .attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img')
      .attr('aria-label', `Calibration curve for ${model.name}: predicted probability against observed positive rate.`)
    g.selectAll('*').remove()
    const cg = g.append('g').attr('transform', `translate(${m.left},${m.top})`)
    const s = d3.scaleLinear().domain([0, 1]).range([0, iw])
    cg.append('line')
      .attr('x1', s(0)).attr('y1', s(0))
      .attr('x2', s(1)).attr('y2', s(1))
      .attr('stroke', dim).attr('stroke-dasharray', '4 4').attr('stroke-opacity', 0.5)
    if (calib.length) {
      const line = d3
        .line<[number, number, number]>()
        .x((d) => s(d[0]))
        .y((d) => s(d[1]))
      cg.append('path')
        .attr('d', line(calib))
        .attr('fill', 'none')
        .attr('stroke', model.color)
        .attr('stroke-width', 2)
      cg.selectAll('circle')
        .data(calib)
        .join('circle')
        .attr('cx', (d) => s(d[0]))
        .attr('cy', (d) => s(d[1]))
        .attr('r', 3.5)
        .attr('fill', model.color)
        .attr('fill-opacity', 0.85)
    }
    for (const t of [0, 0.5, 1]) {
      cg.append('line').attr('x1', s(t)).attr('x2', s(t)).attr('y1', 0).attr('y2', ih)
        .attr('stroke', dim).attr('stroke-opacity', 0.2)
      cg.append('line').attr('y1', s(t)).attr('y2', s(t)).attr('x1', 0).attr('x2', iw)
        .attr('stroke', dim).attr('stroke-opacity', 0.2)
    }
    cg.append('text').attr('x', iw / 2).attr('y', ih + 22).attr('text-anchor', 'middle')
      .attr('fill', dim).style('font-size', '10px').text('Predicted probability')
    cg.append('text').attr('transform', 'rotate(-90)').attr('x', -ih / 2).attr('y', -28)
      .attr('text-anchor', 'middle').attr('fill', dim).style('font-size', '10px')
      .text('Observed rate')
  }, [calib, model, calibSize, themeVersion])

  // ---- precision-recall panel (D3) ----
  useEffect(() => {
    const el = prRef.current
    if (!el || !model) return
    const W = Math.max(el.clientWidth, 200)
    const H = el.clientHeight
    if (W < 60 || H < 60) return
    const m = { top: 10, right: 12, bottom: 30, left: 40 }
    const iw = W - m.left - m.right
    const ih = H - m.top - m.bottom
    const dim = cssVar('--text-dim', '#a7b1c9')
    const g = d3
      .select(el)
      .selectAll<SVGSVGElement, unknown>('svg')
      .data([0])
      .join('svg')
      .attr('width', '100%')
      .attr('height', H)
      .attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img')
      .attr('aria-label', `Precision-recall curve for ${model.name} with the current operating point.`)
    g.selectAll('*').remove()
    const pg = g.append('g').attr('transform', `translate(${m.left},${m.top})`)
    const x = d3.scaleLinear().domain([0, 1]).range([0, iw])
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0])
    for (const t of [0, 0.5, 1]) {
      pg.append('line').attr('x1', x(t)).attr('x2', x(t)).attr('y1', 0).attr('y2', ih)
        .attr('stroke', dim).attr('stroke-opacity', 0.2)
      pg.append('line').attr('y1', y(t)).attr('y2', y(t)).attr('x1', 0).attr('x2', iw)
        .attr('stroke', dim).attr('stroke-opacity', 0.2)
    }
    if (pr.length) {
      const line = d3
        .line<[number, number, number]>()
        .x((d) => x(d[0]))
        .y((d) => y(d[1]))
        .curve(d3.curveMonotoneX)
      pg.append('path').attr('d', line(pr)).attr('fill', 'none').attr('stroke', model.color).attr('stroke-width', 2)
      const op = prPointAt(threshold)
      if (op) {
        pg.append('circle').attr('cx', x(op[0])).attr('cy', y(op[1])).attr('r', 4.5)
          .attr('fill', cssVar('--accent', '#2dd4bf'))
          .attr('stroke', cssVar('--bg', '#070b16')).attr('stroke-width', 1.5)
      }
    }
    const axB = pg.append('g').attr('transform', `translate(0,${ih})`).call(d3.axisBottom(x).ticks(4).tickFormat(d3.format('.0%')))
    const axL = pg.append('g').call(d3.axisLeft(y).ticks(4).tickFormat(d3.format('.0%')))
    for (const a of [axB, axL]) {
      a.select('.domain').attr('stroke', dim)
      a.selectAll('line').attr('stroke', dim)
      a.selectAll('text').attr('fill', dim).style('font-size', '9px')
    }
    pg.append('text').attr('x', iw / 2).attr('y', ih + 22).attr('text-anchor', 'middle')
      .attr('fill', dim).style('font-size', '10px').text('Recall')
    pg.append('text').attr('transform', 'rotate(-90)').attr('x', -ih / 2).attr('y', -28)
      .attr('text-anchor', 'middle').attr('fill', dim).style('font-size', '10px').text('Precision')
  }, [pr, model, threshold, prSize, themeVersion])

  // ---- probability histogram (chart.js, lazy) ----
  useEffect(() => {
    if (!lib || !model) return
    const canvas = histCanvasRef.current
    if (!canvas) return
    // Idempotent: FeatureExplorer registers the same bar pieces; Legend added
    // for the class legend here.
    const { Chart, BarController, BarElement, CategoryScale, LinearScale, Legend, Tooltip } = lib
    Chart.register(BarController, BarElement, CategoryScale, LinearScale, Legend, Tooltip)
    const p = decoded.probs[model.id] ?? decoded.probs[fallbackId]
    const y = decoded.y
    const BINS = 25
    const pos = new Array(BINS).fill(0)
    const neg = new Array(BINS).fill(0)
    let nPos = 0
    let nNeg = 0
    for (let i = 0; i < decoded.n; i++) {
      const b = Math.min(BINS - 1, Math.floor(p[i] * BINS))
      if (y[i] === 1) {
        pos[b]++
        nPos++
      } else {
        neg[b]++
        nNeg++
      }
    }
    const dens = (v: number, total: number) => (total ? v / total : 0)
    const labels = Array.from({ length: BINS }, (_, i) => ((i + 0.5) / BINS).toFixed(2))
    chartRef.current?.destroy()
    chartRef.current = new lib.Chart(canvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            label: 'Diabetes / prediabetes',
            data: pos.map((v) => dens(v, nPos)),
            backgroundColor: withAlpha(cssVar('--risk', '#f97316'), 0.55),
            borderWidth: 0,
          },
          {
            label: 'No diabetes',
            data: neg.map((v) => dens(v, nNeg)),
            backgroundColor: withAlpha(cssVar('--safe', '#38bdf8'), 0.45),
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: {
            title: { display: true, text: 'Predicted P(positive)' },
            ticks: { maxTicksLimit: 9, color: cssVar('--text-dim', '#a7b1c9') },
          },
          y: {
            title: { display: true, text: 'Share of that class' },
            ticks: { color: cssVar('--text-dim', '#a7b1c9') },
          },
        },
        plugins: {
          legend: { labels: { color: cssVar('--text-dim', '#a7b1c9') } },
        },
      },
    })
    return () => {
      chartRef.current?.destroy()
      chartRef.current = null
    }
  }, [lib, model, decoded, themeVersion])

  return (
    <div className="adv" ref={hostRef}>
      <div className="adv__panels">
        <div className="adv__panel">
          <h4 className="adv__ptitle">Calibration</h4>
          <div className="adv__svg" ref={calibRef} style={{ height: 190 }} />
        </div>
        <div className="adv__panel">
          <h4 className="adv__ptitle">Precision–recall</h4>
          <div className="adv__svg" ref={prRef} style={{ height: 190 }} />
        </div>
        <div className="adv__panel adv__panel--hist">
          <h4 className="adv__ptitle">Predicted probabilities</h4>
          <div className="adv__hist">
            <canvas ref={histCanvasRef} role="img" aria-label={`Predicted probability distribution for ${model?.name ?? 'the model'}, positive and negative classes.`} />
          </div>
        </div>
      </div>
      <p className="adv__note">
        Computed in your browser from 8,000 held-out respondents (class ratio matching the test
        set). Calibration hugs the diagonal where models are well-calibrated; precision-recall is
        the honest ranking view at a 13.9% base rate — notice it punishes the weakest models far
        more than the ROC does.
      </p>
    </div>
  )
}
