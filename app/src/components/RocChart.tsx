import { useEffect, useRef } from 'react'
import * as d3 from 'd3'

import type { ModelCurves, ModelMeta } from '../data/appData'
import { useSize } from '../lib/useSize'
import { cssVar, useThemeVersion } from '../lib/theme'

/**
 * Overlaid ROC curves (plan §5.1, signature chart #1): every selected model on
 * one panel with the chance diagonal, a hover crosshair reading off each
 * model's TPR at the cursor's FPR, and click-to-focus. Colors come from the
 * per-model accents; everything else from design tokens, so the M6 theme swap
 * re-skins it.
 */
export default function RocChart({
  models,
  curves,
  focus,
  onFocus,
  winnerId,
  youden,
}: {
  models: ModelMeta[]
  curves: Record<string, ModelCurves>
  focus: string | null
  onFocus: (id: string | null) => void
  winnerId: string
  youden: number
}) {
  const [ref, { w }] = useSize<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement | null>(null)
  const tipRef = useRef<HTMLDivElement | null>(null)
  const h = 340

  const themeVersion = useThemeVersion()

  useEffect(() => {
    const svgEl = svgRef.current
    const tip = tipRef.current
    if (!svgEl || !tip) return

    const W = Math.max(w, 280)
    const margin = { top: 14, right: 16, bottom: 34, left: 44 }
    const iw = W - margin.left - margin.right
    const ih = h - margin.top - margin.bottom
    if (iw <= 10 || ih <= 10) return

    const dim = cssVar('--text-faint', '#6d7896')
    const accent = cssVar('--accent', '#2dd4bf')

    const svg = d3
      .select(svgEl)
      .attr('viewBox', `0 0 ${W} ${h}`)
      .attr('width', '100%')
      .attr('height', h)
      .attr('role', 'img')
      .attr('aria-label', 'Receiver operating characteristic curves, overlaid, for the selected models against the chance diagonal.')
    svg.selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    const x = d3.scaleLinear().domain([0, 1]).range([0, iw])
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0])

    // grid
    g.append('g')
      .attr('class', 'roc__grid')
      .selectAll('line')
      .data(d3.range(0, 1.0001, 0.25))
      .join('line')
      .attr('x1', (d) => x(d))
      .attr('x2', (d) => x(d))
      .attr('y1', 0)
      .attr('y2', ih)
      .attr('stroke', dim)
      .attr('stroke-opacity', 0.18)
    g.append('g')
      .attr('class', 'roc__grid')
      .selectAll('line')
      .data(d3.range(0, 1.0001, 0.25))
      .join('line')
      .attr('y1', (d) => y(d))
      .attr('y2', (d) => y(d))
      .attr('x1', 0)
      .attr('x2', iw)
      .attr('stroke', dim)
      .attr('stroke-opacity', 0.18)

    // chance diagonal
    g.append('line')
      .attr('x1', x(0))
      .attr('y1', y(0))
      .attr('x2', x(1))
      .attr('y2', y(1))
      .attr('stroke', dim)
      .attr('stroke-dasharray', '4 4')
      .attr('stroke-width', 1)

    // Youden-J operating marker (winner): vertical dashed at the threshold
    g.append('line')
      .attr('x1', x(youden))
      .attr('x2', x(youden))
      .attr('y1', 0)
      .attr('y2', ih)
      .attr('stroke', accent)
      .attr('stroke-opacity', 0.5)
      .attr('stroke-dasharray', '3 4')
      .attr('stroke-width', 1)

    const line = d3
      .line<[number, number]>()
      .x((d) => x(d[0]))
      .y((d) => y(d[1]))
      .curve(d3.curveMonotoneX)

    // model curves
    const ordered = models
      .slice()
      .sort((a, b) => (focus === a.id ? 1 : 0) - (focus === b.id ? 1 : 0))
    for (const m of ordered) {
      const c = curves[m.id]
      if (!c) continue
      const { fpr, tpr } = c.roc
      const pts = fpr.map((f, i) => [f, tpr[i]] as [number, number])
      const isFocus = focus === m.id
      const isDim = focus !== null && !isFocus
      // (No per-path click handler: the hover overlay below sits on top and
      //  resolves clicks to the *nearest* curve — much easier to hit than a
      //  2 px path, and keyboard/AT users have the chip + data table.)
      g.append('path')
        .datum(pts)
        .attr('d', line)
        .attr('fill', 'none')
        .attr('stroke', m.color)
        .attr('stroke-width', isFocus ? 3 : 2)
        .attr('stroke-opacity', isDim ? 0.22 : 1)
        .attr('class', 'roc__curve')
    }

    // hover crosshair + tooltip
    const cross = g
      .append('line')
      .attr('class', 'roc__cross')
      .attr('y1', 0)
      .attr('y2', ih)
      .attr('stroke', accent)
      .attr('stroke-width', 1)
      .attr('stroke-opacity', 0)
    const dots = g.append('g').attr('class', 'roc__dots')

    const nearest = (arr: number[], target: number): number => {
      let bi = 0
      let bd = Infinity
      for (let i = 0; i < arr.length; i++) {
        const d = Math.abs(arr[i] - target)
        if (d < bd) {
          bd = d
          bi = i
        }
      }
      return bi
    }

    g
      .append('rect')
      .attr('width', iw)
      .attr('height', ih)
      .attr('fill', 'transparent')
      .style('cursor', 'crosshair')
      .on('click', (ev: MouseEvent) => {
        const [mx, my] = d3.pointer(ev)
        const fpr = Math.max(0, Math.min(1, x.invert(mx)))
        let bestId: string | null = null
        let bestDist = Infinity
        for (const m of models) {
          const c = curves[m.id]
          if (!c) continue
          const i = nearest(c.roc.fpr, fpr)
          const dist = Math.abs(y(c.roc.tpr[i]) - my)
          if (dist < bestDist) {
            bestDist = dist
            bestId = m.id
          }
        }
        if (bestId) onFocus(focus === bestId ? null : bestId)
      })
      .on('mousemove', (ev: MouseEvent) => {
        const [mx] = d3.pointer(ev)
        const fpr = Math.max(0, Math.min(1, x.invert(mx)))
        cross.attr('x1', x(fpr)).attr('x2', x(fpr)).attr('stroke-opacity', 0.6)
        const rows: string[] = []
        dots.selectAll<SVGCircleElement, ModelMeta>('circle').remove()
        for (const m of models) {
          const c = curves[m.id]
          if (!c) continue
          const i = nearest(c.roc.fpr, fpr)
          const isDim = focus !== null && focus !== m.id
          dots
            .append('circle')
            .datum(m)
            .attr('cx', x(c.roc.fpr[i]))
            .attr('cy', y(c.roc.tpr[i]))
            .attr('r', 3.5)
            .attr('fill', m.color)
            .attr('fill-opacity', isDim ? 0.3 : 1)
            .attr('stroke', cssVar('--bg', '#070b16'))
            .attr('stroke-width', 1.5)
          rows.push(
            `${m.name}  TPR ${c.roc.tpr[i].toFixed(2)} · FPR ${c.roc.fpr[i].toFixed(2)}`,
          )
        }
        tip.hidden = false
        tip.style.opacity = '1'
        tip.innerHTML = `<div class="tip__fpr">FPR ${fpr.toFixed(2)}</div>` + rows
          .map((r) => `<div class="tip__row">${r}</div>`)
          .join('')
        const box = svgEl.getBoundingClientRect()
        const px = ev.clientX - box.left + 14
        const py = ev.clientY - box.top + 14
        tip.style.left = `${Math.min(px, box.width - 190)}px`
        tip.style.top = `${Math.max(py, 8)}px`
      })
      .on('mouseleave', () => {
        cross.attr('stroke-opacity', 0)
        dots.selectAll('circle').remove()
        tip.hidden = true
        tip.style.opacity = '0'
      })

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
      .attr('x', iw / 2)
      .attr('y', ih + 28)
      .attr('text-anchor', 'middle')
      .attr('fill', dim)
      .style('font-size', '11px')
      .text('False positive rate (1 − specificity)')
    g.append('text')
      .attr('transform', 'rotate(-90)')
      .attr('x', -ih / 2)
      .attr('y', -30)
      .attr('text-anchor', 'middle')
      .attr('fill', dim)
      .style('font-size', '11px')
      .text('True positive rate (sensitivity)')
  }, [models, curves, focus, w, h, winnerId, youden, onFocus, themeVersion])

  return (
    <div className="roc" ref={ref} style={{ height: h + 32 }}>
      <svg ref={svgRef} />
      <div className="roc__legend">
        {models.map((m) => (
          <span key={m.id} className={`ss__legend-item${focus && focus !== m.id ? ' ss__legend-item--dim' : ''}`} style={{ color: m.color }}>
            <i aria-hidden="true" style={{ background: m.color }} />
            {m.name} · {m.auroc.toFixed(3)}
          </span>
        ))}
      </div>
      <div ref={tipRef} className="tooltip" hidden aria-hidden="true" />
    </div>
  )
}
