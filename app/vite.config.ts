import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The site publishes at https://cgwilson29.github.io/CAI5735_Final_Project/
// (built by `.github/workflows/deploy-pages.yml`). Local dev stays at `/`
// so the app behaves like a normal local site.
const base = process.env.GITHUB_ACTIONS === 'true' ? '/CAI5735_Final_Project/' : '/'

export default defineConfig({
  base,
  plugins: [react()],
})
