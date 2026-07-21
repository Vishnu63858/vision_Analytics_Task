import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In production the build (web/dist) is served by the FastAPI backend on the
// same origin, so API calls are relative. In dev (`npm run dev`), Vite proxies
// API/file paths to the backend so you get hot-reload while the Python API runs.
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,            // expose dev server on the LAN (Windows laptop)
    proxy: {
      '/api':      'http://127.0.0.1:5050',
      '/evidence': 'http://127.0.0.1:5050',
      '/challan':  'http://127.0.0.1:5050',
    },
  },
  build: { outDir: 'dist' },
})
