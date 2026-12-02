import { useEffect, useRef } from 'react'

/**
 * The "Explore" modal — the single entry point to the two guided experiences
 * (plan §7, decision 5): a narrated video walkthrough (YouTube in a popup) and
 * a non-video interactive tour. The persistent nav "Explore" button re-opens
 * this selector at any time.
 *
 * M1 state: both options are present but disabled — the tour lands in M5 and
 * the video shows "coming soon" until `VIDEO_YOUTUBE_ID` is set after upload.
 * Skip/close work for real, so first-time visitors are never trapped.
 */
export default function ExploreModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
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

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="explore-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal__head">
          <div>
            <h2 className="modal__title" id="explore-title">
              Explore the project
            </h2>
            <p className="modal__sub">
              Two ways to get oriented — pick one. You can always come back with the{' '}
              <strong>Explore</strong> button up top.
            </p>
          </div>
          <button className="icon-btn" ref={closeRef} type="button" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>

        <div className="modal__options">
          <button className="modal__option" type="button" disabled aria-disabled="true">
            <span className="modal__option-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <path d="M8 5.5v13l11-6.5-11-6.5z" />
              </svg>
            </span>
            <span className="modal__option-title">Watch the walkthrough</span>
            <span className="modal__option-body">
              A short narrated video of every section, recorded from the live app.
            </span>
            <span className="badge badge--muted" role="status">
              Coming soon
            </span>
          </button>

          <button className="modal__option" type="button" disabled aria-disabled="true">
            <span className="modal__option-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <path d="M12 2l2.4 6.6L21 11l-6.6 2.4L12 20l-2.4-6.6L3 11l6.6-2.4L12 2z" />
              </svg>
            </span>
            <span className="modal__option-title">Take the guided tour</span>
            <span className="modal__option-body">
              A step-by-step interactive walkthrough pinned to each part of the page.
            </span>
            <span className="badge badge--muted" role="status">
              Arrives in M5
            </span>
          </button>
        </div>

        <div className="modal__foot">
          <button className="btn btn--ghost btn--sm" type="button" onClick={onClose}>
            Skip for now
          </button>
        </div>
      </div>
    </div>
  )
}
