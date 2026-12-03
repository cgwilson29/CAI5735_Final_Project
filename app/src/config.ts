/**
 * Deployment-time toggles, in one place (plan §7/§14).
 * The site is relative-pathed (Vite BASE_URL), so no origin is hardcoded.
 */

/**
 * YouTube ID of the ~5-minute walkthrough video (upload → unlisted → paste
 * the id here). Empty string = the Explore modal shows "coming soon" for the
 * video option; the interactive tour remains available either way.
 */
export const VIDEO_YOUTUBE_ID = ''

/**
 * Delay before auto-opening the Explore modal on a FIRST visit (once per
 * browser; any close or choice records the visit in localStorage).
 */
export const EXPLORE_AUTO_DELAY_MS = 1200

/** localStorage key set after the Explore modal has been seen or dismissed. */
export const EXPLORE_SEEN_KEY = 'cai5735-explore-seen'
