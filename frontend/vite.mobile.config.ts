import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

/**
 * The phone companion's page, built on its own into dist/mobile/ and served
 * at /mobile. A separate build rather than a second entry of the dashboard's
 * so that everything the phone loads lives under /mobile/: before a phone is
 * paired, that prefix (plus /api/pair) is all the server will hand it, and
 * nothing of the dashboard's bundle has to be opened up to get pairing to
 * work. Run after the main build, which empties dist/ first.
 */
export default defineConfig({
  root: fileURLToPath(new URL('./mobile', import.meta.url)),
  base: '/mobile/',
  publicDir: false,
  plugins: [react(), tailwindcss()],
  server: {
    fs: { allow: [fileURLToPath(new URL('.', import.meta.url))] },
    proxy: { '/api': 'http://127.0.0.1:5000' },
  },
  build: {
    outDir: fileURLToPath(new URL('./dist/mobile', import.meta.url)),
    emptyOutDir: true,
  },
})
