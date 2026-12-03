import { useEffect, useRef } from 'react'
import * as d3 from 'd3'

import type { ModelCurves, ModelMeta } from '../data/appData'
import { operatingPoint } from '../lib/curves'
import { useSize } from '../lib/useSize'
import { cssVar, useThemeVersion } from '../lib/theme'

/**
 * Sensitivity & specificity vs threshold (plan §5.2 — *the* signature chart).
 * For every selected model: solid line = sensitivity, dashed = specificity.
 * The global slider draws the vertical operating line and live dots, so the
 * single view *is* the threshold justification: drag it and watch the two
 * error types trade off, per model, against the 0.50 convention.
 */
export default function SensSpecChart({
  models,
  curves,
  threshold,
  youden,
  winnerId,
}: {
  models: ModelMeta[]
  curves: Record<string, ModelCurves>
  threshold: number
  youden: number
  winnerId: string
}) {
  const [ref, { w }] = useSize<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement | null>(null)
  const legendRef = useRef<HTMLDivElement | null>(null)
  const h = 320

  const themeVersion = useThemeVersion()

  useEffect(() => {
    const svgEl = svgRef.current
    const legend = legendRef.current
    if (!svgEl || !legend) return

    const W = Math.max(w, 280)
    const margin = { top: 16, right: 16, bottom: 34, left: 44 }
    const iw = W - margin.left - margin.right
    const ih = h - margin.top - margin.bottom
    if (iw <= 10 || ih <= 10) return

    const dim = cssVar('--text-dim', '#a7b1c9')
    const accent = cssVar('--accent', '#2dd4bf')

    const svg = d3
      .select(svgEl)
      .attr('viewBox', `0 0 ${W} ${h}`)
      .attr('width', '100%')
      .attr('height', h)
      .attr('role', 'img')
      .attr(
        'aria-label',
        `Sensitivity and specificity against the decision threshold for ${models.length} model or models, at threshold ${threshold.toFixed(2)}.`,
      )
    svg.selectAll('*').remove()
    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    const x = d3.scaleLinear().domain([0, 1]).range([0, iw])
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0])

    // grid at 0/0.5/1
    for (const t of [0, 0.5, 1]) {
      g.append('line')
        .attr('x1', x(t)).attr('x2', x(t)).attr('y1', 0).attr('y2', ih)
        .attr('stroke', dim).attr('stroke-opacity', 0.15)
      g.append('line')
        .attr('y1', y(t)).attr('y2', y(t)).attr('x1', 0).attr('x2', iw)
        .attr('stroke', dim).attr('stroke-opacity', 0.15)
    }

    // the 0.50 convention, for reference
    g.append('line')
      .attr('x1', x(0.5)).attr('x2', x(0.5)).attr('y1', 0).attr('y2', ih)
      .attr('stroke', dim).attr('stroke-dasharray', '2 4').attr('stroke-opacity', 0.5)
    g.append('text')
      .attr('x', x(0.5) + 4).attr('y', 12)
      .attr('fill', dim).attr('fill-opacity', 0.7)
      .style('font-size', '10px')
      .text('0.50 default')

    // operating line (the slider)
    g.append('line')
      .attr('x1', x(threshold)).attr('x2', x(threshold)).attr('y1', 0).attr('y2', ih)
      .attr('stroke', accent).attr('stroke-width', 1.5).attr('stroke-opacity', 0.85)

    // Youden-J marker for the winner
    g.append('path')
      .attr('d', `M ${x(youden) - 5} ${ih + 8} L ${x(youden) + 5} ${ih + 8} L ${x(youden)} ${ih + 15} Z`)
      .attr('fill', cssVar('--good', '#34d399'))
      .attr('fill-opacity', 0.9)

    const line = d3
      .line<[number, number]>()
      .x((d) => x(d[0]))
      .y((d) => y(d[1]))
      .curve(d3.curveMonotoneX)

    const visible = models
    for (const m of visible) {
      const c = curves[m.id]
      if (!c) continue
      const sensPts = c.thresholds.map((t, i) => [t, c.sensitivity[i]] as [number, number])
      const specPts = c.thresholds.map((t, i) => [t, c.specificity[i]] as [number, number])
      g.append('path')
        .datum(sensPts).attr('d', line).attr('fill', 'none')
        .attr('stroke', m.color).attr('stroke-width', 2)
      g.append('path')
        .datum(specPts).attr('d', line).attr('fill', 'none')
        .attr('stroke', m.color).attr('stroke-width', 2)
        .attr('stroke-dasharray', '5 4')
    }

    // live operating-point dots
    const dots = g.append('g')
    for (const m of visible) {
      const c = curves[m.id]
      if (!c) continue
      const op = operatingPoint(c, threshold)
      dots.append('circle')
        .attr('cx', x(threshold)).attr('cy', y(op.sensitivity))
        .attr('r', 4).attr('fill', m.color)
        .attr('stroke', cssVar('--bg', '#070b16')).attr('stroke-width', 1.5)
      dots.append('circle')
        .attr('cx', x(threshold)).attr('cy', y(op.specificity))
        .attr('r', 4).attr('fill', m.color)
        .attr('fill-opacity', 0.55)
        .attr('stroke', cssVar('--bg', '#070b16')).attr('stroke-width', 1.5)
    }

    // axes
    const axBottom = g
      .append('g')
      .attr('transform', `translate(0,${ih})`)
      .call(d3.axisBottom(x).ticks(5).tickFormat(d3.format('.0%')))
    const axLeft = g.append('g').call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')))
    for (const a of [axBottom, axLeft]) {
      a.select('.domain').attr('stroke', dim)
      a.selectAll('line').attr('stroke', dim)
      a.selectAll('text').attr('fill', dim).style('font-size', '10px')
    }
    g.append('text')
      .attr('x', iw / 2).attr('y', ih + 28)
      .attr('text-anchor', 'middle').attr('fill', dim).style('font-size', '11px')
      .text('Decision threshold on predicted probability')
    g.append('text')
      .attr('transform', 'rotate(-90)')
      .attr('x', -ih / 2).attr('y', -30)
      .attr('text-anchor', 'middle').attr('fill', dim).style('font-size', '11px')
      .text('Rate')

    // live legend (DOM — crisp, theme-aware, updates with the slider)
    legend.innerHTML = visible
      .map((m) => {
        const c = curves[m.id]
        if (!c) return ''
        const op = operatingPoint(c, threshold)
        const isWinner = m.id === winnerId
        return (
          `<span class="ss__legend-item" style="color:${m.color}">` +
          `<i aria-hidden="true" style="background:${m.color}"></i>` +
          `${m.name}${isWinner ? ' ★' : ''} — sens ${op.sensitivity.toFixed(2)} / spec ${op.specificity.toFixed(2)}` +
          `</span>`
        )
      })
      .join('')
  }, [models, curves, threshold, w, h, winnerId, youden, themeVersion])

  return (
    <div className="sspec" ref={ref} style={{ height: h + 34 }}>
      <svg ref={svgRef} />
      <div className="sspec__legend" ref={legendRef} aria-live="polite" />
    </div>
  )
}
