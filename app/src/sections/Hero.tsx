import { lazy, Suspense } from 'react'

const PointCloud = lazy(() => import('../components/PointCloud'))

/**
 * Hero — title, one-line RQ, CTAs, and the verified headline numbers.
 * The three.js 50k-respondent point cloud (M3) mounts into `.hero__viz`:
 * lazy chunk after first paint, auto-orbit + drag, and it degrades to the
 * CSS gradient below on low FPS / no WebGL / mobile.
 */
export default function Hero({ onTakeTour }: { onTakeTour: () => void }) {
  const jumpToPlayground = () => {
    document.getElementById('playground')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    window.history.replaceState(null, '', '#playground')
  }

  return (
    <section id="hero" className="section hero" aria-labelledby="hero-title">
      <div className="hero__bg" aria-hidden="true" />
      <div className="hero__grid" aria-hidden="true" />
      <div className="hero__viz" aria-hidden="true">
        <Suspense fallback={null}>
          <PointCloud />
        </Suspense>
      </div>
      <div className="hero__scrim" aria-hidden="true" />
      <div className="hero__inner">
        <div className="hero__panel">
        <span className="eyebrow">CAI 5735 · Final Project</span>
        <h1 className="hero__title" id="hero-title">
          Who to <span className="grad">screen</span>?
        </h1>
        <p className="hero__sub">
          How accurately can self-reported lifestyle, health, and demographic indicators predict
          whether a U.S. adult reports <strong>diabetes or prediabetes</strong> — and which of
          five classifiers does it best?
        </p>
        <div className="hero__ctas">
          <button className="btn btn--primary" type="button" onClick={onTakeTour}>
            ✦ Take the tour
          </button>
          <button className="btn btn--ghost" type="button" onClick={jumpToPlayground}>
            Predict a respondent →
          </button>
        </div>
        <p className="hero__team">Karissa Kocourek &amp; Cameron Wilson</p>
        <div className="hero__stats">
          <div>
            <div className="stat__num">253,680</div>
            <div className="stat__label">U.S. adults surveyed — CDC BRFSS 2015</div>
          </div>
          <div>
            <div className="stat__num">5</div>
            <div className="stat__label">classifiers compared, four algorithm families</div>
          </div>
          <div>
            <div className="stat__num">0.825</div>
            <div className="stat__label">best AUROC — gradient boosting, held-out test set</div>
          </div>
        </div>
        <p className="hero__footnote">
          Every number on this page comes from the verified notebook run (seed 42). The app
          displays and interacts — it never retrains.
        </p>
        </div>
      </div>
    </section>
  )
}
