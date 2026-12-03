/**
 * Deployment-time toggles, in one place (plan §7/§14).
 * The site is relative-pathed (Vite BASE_URL), so no origin is hardcoded.
 */

/**
 * YouTube ID of the ~5-minute walkthrough video (public: https://youtu.be/kNLgj0SsQPg
 * — "CAI5735 Final Project Demo"). Non-empty = the Explore modal embeds the player
 * (youtube-nocookie, muted start); empty string = "coming soon" for the video option.
 * The interactive tour remains available either way.
 */
export const VIDEO_YOUTUBE_ID: string = 'kNLgj0SsQPg'

/**
 * Delay before auto-opening the Explore modal on a FIRST visit (once per
 * browser; any close or choice records the visit in localStorage).
 */
export const EXPLORE_AUTO_DELAY_MS = 1200

/** localStorage key set after the Explore modal has been seen or dismissed. */
export const EXPLORE_SEEN_KEY = 'cai5735-explore-seen'
