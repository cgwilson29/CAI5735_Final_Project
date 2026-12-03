import { useEffect, useState } from 'react'
import type { MouseEvent } from 'react'

import { getAppTheme, setAppTheme, type AppTheme } from '../lib/theme'

export const SECTIONS = [
  { id: 'hero', label: 'Overview' },
  { id: 'research-question', label: 'Question' },
  { id: 'dataset', label: 'Dataset' },
  { id: 'models', label: 'Models' },
  { id: 'results', label: 'Results' },
  { id: 'playground', label: 'Playground' },
] as const

export type SectionId = (typeof SECTIONS)[number]['id']

/**
 * Sticky top navigation with scroll-spy (no router: GitHub Pages is a flat
 * static site, so a single scrolling page with anchor links avoids 404s).
 */
export default function TopNav({ onExplore }: { onExplore: () => void }) {
  const [active, setActive] = useState<SectionId>('hero')
  const [theme, setTheme] = useState<AppTheme>(() => getAppTheme())

  useEffect(() => {
    const onTheme = () => setTheme(getAppTheme())
    window.addEventListener('app-theme', onTheme)
    return () => window.removeEventListener('app-theme', onTheme)
  }, [])

  const toggleTheme = () => setAppTheme(theme === 'dark' ? 'light' : 'dark')

  useEffect(() => {
    let raf = 0
    const onScroll = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(() => {
        // The section whose top has most recently passed above the nav.
        const y = window.scrollY + 120
        let current: SectionId = 'hero'
        for (const s of SECTIONS) {
          const el = document.getElementById(s.id)
          if (el && el.offsetTop <= y) current = s.id
        }
        // Pinned at the very bottom → highlight the last section.
        if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) {
          current = 'playground'
        }
        setActive(current)
      })
    }
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll, { passive: true })
    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
    }
  }, [])

  const jump = (e: MouseEvent<HTMLAnchorElement>, id: SectionId) => {
    e.preventDefault()
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    window.history.replaceState(null, '', `#${id}`)
  }

  return (
    <nav className="topnav" aria-label="Sections">
      <div className="topnav__inner">
        <a className="topnav__brand" href="#hero" onClick={(e) => jump(e, 'hero')}>
          <img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" aria-hidden="true" />
          CAI&nbsp;5735 <small>· Final Project</small>
        </a>
        <div className="topnav__links">
          {SECTIONS.map((s) => (
            <a
              key={s.id}
              href={`#${s.id}`}
              className={`topnav__link${active === s.id ? ' is-active' : ''}`}
              aria-current={active === s.id ? 'true' : undefined}
              onClick={(e) => jump(e, s.id)}
            >
              {s.label}
            </a>
          ))}
        </div>
        <button
          className="icon-btn"
          type="button"
          id="theme-toggle"
          onClick={toggleTheme}
          aria-pressed={theme === 'light'}
          aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            {theme === 'dark' ? (
              <>
                <circle cx="12" cy="12" r="4" fill="currentColor" />
                <path
                  d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5 5l1.8 1.8M17.2 17.2L19 19M19 5l-1.8 1.8M6.8 17.2L5 19"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  fill="none"
                />
              </>
            ) : (
              <path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z" fill="currentColor" />
            )}
          </svg>
        </button>
        <button className="btn btn--ghost btn--sm" type="button" onClick={onExplore} id="explore-btn">
          ✦ Explore
        </button>
      </div>
    </nav>
  )
}
