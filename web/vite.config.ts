import { defineConfig } from 'vite'
import { svelte } from '@sveltejs/vite-plugin-svelte'

// the same headers as public/_headers (Netlify), so the dev server and the preview are cross-origin isolated too
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

export default defineConfig({
  plugins: [svelte()],
  base: './',
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es' },
  build: { target: 'es2022' },
})
