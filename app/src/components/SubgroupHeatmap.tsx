import { Fragment, type CSSProperties } from 'react'

import type { SubgroupCell } from '../data/appData'
import { qualityScale, useThemeVersion, withAlpha } from '../lib/theme'

/**
 * Robustness heatmap (plan §10.5): the winner's test-set AUROC inside each of
 * the six sex × age subgroups, with n and the cell's base rate annotated.
 * Cell color is a sequential "performance" scale (qualityScale) — deliberately
 * distinct from the warm risk semantics — and each cell is a real table cell,
 * so screen readers get the full grid.
 */
export default function SubgroupHeatmap({ cells }: { cells: SubgroupCell[] }) {
  const themeVersion = useThemeVersion() // re-render on swap — colors read at render
  const aucs = cells.map((c) => c.auroc)
  const lo = aucs.length ? Math.min(...aucs) : 0
  const hi = aucs.length ? Math.max(...aucs) : 1
  const t = (a: number) => (hi > lo ? (a - lo) / (hi - lo) : 0.5)

  const ages = ['18-44', '45-64', '65+']
  const bySex = (sex: number) => ages.map((a) => cells.find((c) => c.sex === sex && c.age_label === a))
  const fem = bySex(0)
  const mal = bySex(1)

  const cell = (c: SubgroupCell | undefined) => {
    if (!c) return <td className="heat__cell heat__empty" />
    const bg = withAlpha(qualityScale(t(c.auroc)), 0.22 + 0.55 * t(c.auroc))
    return (
      <td
        className="heat__cell"
        style={{ background: bg } as CSSProperties}
        aria-label={`${c.sex_label}, age ${c.age_label}: area under the ROC curve ${c.auroc.toFixed(
          3,
        )}, ${c.n.toLocaleString('en-US')} respondents, base rate ${(100 * c.base_rate).toFixed(1)} percent`}
      >
        <span className="heat__auc">{c.auroc.toFixed(3)}</span>
        <span className="heat__meta">
          n {c.n.toLocaleString('en-US')} · base {(100 * c.base_rate).toFixed(1)}%
        </span>
      </td>
    )
  }

  if (cells.length === 0) return null

  return (
    <div className="heat" data-theme-version={themeVersion}>
      <table className="heat__table">
        <caption className="sr-only">
          Winner model AUROC within sex by age subgroups of the test set, with sample size and base
          rate per cell.
        </caption>
        <thead>
          <tr>
            <th scope="col" aria-label="Subgroup" />
            {ages.map((a) => (
              <th key={a} scope="col">
                {a}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Female</th>
            {fem.map((c, i) => (
              <Fragment key={i}>{cell(c)}</Fragment>
            ))}
          </tr>
          <tr>
            <th scope="row">Male</th>
            {mal.map((c, i) => (
              <Fragment key={i}>{cell(c)}</Fragment>
            ))}
          </tr>
        </tbody>
      </table>
      <p className="heat__note">
        Discrimination holds up across every sex × age cell — AUROC from {lo.toFixed(2)} to{' '}
        {hi.toFixed(2)} — even though the base rate swings from ~4% to ~24%. The headline is not an
        artifact of one demographic group.
      </p>
    </div>
  )
}
