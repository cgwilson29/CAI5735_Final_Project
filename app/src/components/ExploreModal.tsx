import { useEffect, useRef, useState } from 'react'

import { VIDEO_YOUTUBE_ID } from '../config'

/**
 * The "Explore" modal — the single entry point to the two guided experiences
 * (plan §7, decision 5): a narrated video walkthrough (YouTube, 16:9, muted
 * start) and the non-video interactive tour (Shepherd; App closes this modal
 * first, so the overlay owns the page). The nav "Explore" button re-opens the
 * selector at any time; first visitors see it once, ~1.2 s after load.
 *
 * The video is gated by `VIDEO_YOUTUBE_ID` (config.ts): until the upload
 * lands, that option reads "coming soon" while the tour is fully live.
 */
export default function ExploreModal({
  open,
  onClose,
  onTour,
}: {
  open: boolean
  onClose: () => void
  onTour: () => void
}) {
  const closeRef = useRef<HTMLButtonElement>(null)
  const [showVideo, setShowVideo] = useState(false)

  const videoReady = VIDEO_YOUTUBE_ID !== ''

  useEffect(() => {
    if (!open) {
      setShowVideo(false)
      return
    }
    closeRef.current?.focus()
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
    }
  }, [open, onClose])

  if (!open) return null

  const head = (
    <div className="modal__head">
      <div>
        <h2 className="modal__title" id="explore-title">
          {showVideo && videoReady ? 'The walkthrough' : 'Explore the project'}
        </h2>
        <p className="modal__sub">
          {showVideo && videoReady ? (
            <>
              A short narrated tour of every section, recorded from the live app. It starts{' '}
              <strong>muted</strong> — unmute when you are ready.
            </>
          ) : (
            <>
              Two ways to get oriented — pick one. You can always come back with the{' '}
              <strong>Explore</strong> button up top.
            </>
          )}
        </p>
      </div>
      <button className="icon-btn" ref={closeRef} type="button" onClick={onClose} aria-label="Close">
        ✕
      </button>
    </div>
  )

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="explore-title"
        onClick={(e) => e.stopPropagation()}
      >
        {head}

        {showVideo && videoReady ? (
          <>
            <div className="modal__video">
              <iframe
                src={`https://www.youtube-nocookie.com/embed/${VIDEO_YOUTUBE_ID}?autoplay=1&mute=1&rel=0`}
                title="Project walkthrough video"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowFullScreen
              />
            </div>
            <div className="modal__foot">
              <button className="btn btn--ghost btn--sm" type="button" onClick={() => setShowVideo(false)}>
                Back to options
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="modal__options">
              <button
                className="modal__option"
                type="button"
                disabled={!videoReady}
                aria-disabled={!videoReady}
                onClick={videoReady ? () => setShowVideo(true) : undefined}
              >
                <span className="modal__option-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24">
                    <path d="M8 5.5v13l11-6.5-11-6.5z" />
                  </svg>
                </span>
                <span className="modal__option-title">Watch the walkthrough</span>
                <span className="modal__option-body">
                  A short narrated video of every section, recorded from the live app.
                </span>
                <span className={`badge${videoReady ? '' : ' badge--muted'}`} role="status">
                  {videoReady ? 'Available' : 'Coming soon'}
                </span>
              </button>

              <button
                className="modal__option"
                type="button"
                onClick={() => {
                  onClose()
                  onTour()
                }}
              >
                <span className="modal__option-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24">
                    <path d="M12 2l2.4 6.6L21 11l-6.6 2.4L12 20l-2.4-6.6L3 11l6.6-2.4L12 2z" />
                  </svg>
                </span>
                <span className="modal__option-title">Take the guided tour</span>
                <span className="modal__option-body">
                  A step-by-step interactive walkthrough pinned to each part of the page.
                </span>
                <span className="badge" role="status">
                  Interactive
                </span>
              </button>
            </div>

            <div className="modal__foot">
              <button className="btn btn--ghost btn--sm" type="button" onClick={onClose}>
                Skip for now
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
