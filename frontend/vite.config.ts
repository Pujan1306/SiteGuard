import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'

// Rolldown-powered Vite + Tailwind CSS v4. In development, /api is proxied to FastAPI.
export default defineConfig({
  plugins: [tailwindcss()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})
