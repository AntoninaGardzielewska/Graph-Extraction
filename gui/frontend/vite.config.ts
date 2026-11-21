import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In dev, forward /api to the backend so the app uses same-origin requests,
// exactly like the nginx setup in Docker.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': process.env.API_PROXY_TARGET ?? 'http://localhost:8000',
    },
  },
})
