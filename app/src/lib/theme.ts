/**
 * Shared theming helpers for chart components.
 *
 * Every color a chart uses comes from the design tokens in theme.css (read at
 * runtime) or from the per-model accents stored in app-data.json — so the M6
 * token swap re-skins the charts with zero component changes.
 */

import { useEffect, useState } from 'react'

const rootStyle = () => getComputedStyle(document.documentElement)

/** Read a design token (e.g. `--risk`), with a fallback for SSR/odd states. */
export function cssVar(name: string, fallback: string): string {
  return rootStyle().getPropertyValue(name).trim() || fallback
}

/** `#rrggbb` (or `#rgb`) + alpha → `rgba()` string. */
export function hexToRgba(hex: string, alpha: number): string {
  let h = hex.replace('#', '')
  if (h.length === 3) h = h.split('').map((c) => c + c).join('')
  const v = parseInt(h, 16)
  return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${alpha})`
}

function hexToRgb(hex: string): [number, number, number] {
  let h = hex.replace('#', '')
  if (h.length === 3) h = h.split('').map((c) => c + c).join('')
  const v = parseInt(h, 16)
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255]
}

/** Linear blend of two hex colors; t ∈ [0,1] → 0 = from, 1 = to. */
export function mixHex(from: string, to: string, t: number): string {
  const a = hexToRgb(from)
  const b = hexToRgb(to)
  const m = a.map((v, i) => Math.round(v + (b[i] - v) * Math.max(0, Math.min(1, t))))
  return `rgb(${m[0]}, ${m[1]}, ${m[2]})`
}

/**
 * Sequential "performance" scale for quality heatmaps (subgroup AUROC):
 * deep blue (weakest) → accent teal (strongest). Reads as "goodness", not
 * as the risk semantics used by the hero cloud and verdicts.
 */
export function qualityScale(t: number): string {
  const lo = cssVar('--safe-deep', '#0ea5e9')
  const hi = cssVar('--accent', '#2dd4bf')
  return mixHex(lo, hi, t)
}

/** Parse a token or hex color into an rgba() string with the given alpha. */
export function withAlpha(color: string, alpha: number): string {
  const c = color.trim()
  if (c.startsWith('#')) return hexToRgba(c, alpha)
  if (c.startsWith('rgb')) return c.replace('rgb(', 'rgba(').replace(')', `, ${alpha})`)
  return c
}

/* ------------------------------------------------------------------ *
 * App theme (dark / light) — token swap + live re-skin notification
 * ------------------------------------------------------------------ */

export type AppTheme = 'dark' | 'light'

declare global {
  interface WindowEventMap {
    'app-theme': CustomEvent<{ theme: AppTheme }>
  }
}

/**
 * Apply a theme: swap the `data-theme` attribute (every component consumes
 * tokens, so the whole app re-skins), persist the choice, and notify
 * token-reading components (charts, cloud) so they re-render live.
 */
export function setAppTheme(theme: AppTheme): void {
  document.documentElement.dataset.theme = theme
  try {
    localStorage.setItem('cai5735-theme', theme)
  } catch {
    /* storage unavailable — the theme just won't persist */
  }
  window.dispatchEvent(new CustomEvent('app-theme', { detail: { theme } }))
}

/** The theme currently applied on `<html>` (dark is the default). */
export function getAppTheme(): AppTheme {
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
}

/**
 * Bumps on every theme swap. Components that read design tokens at render or
 * effect time include the returned version in their deps, so charts and the
 * hero cloud re-skin live when the theme changes.
 */
export function useThemeVersion(): number {
  const [version, setVersion] = useState(0)
  useEffect(() => {
    const onTheme = () => setVersion((v) => v + 1)
    window.addEventListener('app-theme', onTheme)
    return () => window.removeEventListener('app-theme', onTheme)
  }, [])
  return version
}
