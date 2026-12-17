import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

const backendProxyTarget = process.env.BACKEND_URL || process.env.BACKEND_PROXY_URL || 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    watch: {
      usePolling: true,
    },
    proxy: {
      '/api': {
        target: backendProxyTarget,
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
        configure: (proxy) => {
          // Wrap Vite's default error listener after setup so transient ECONNREFUSED during
          // backend restarts returns a clean 503 JSON instead of spamming terminal stack traces.
          process.nextTick(() => {
            const existing = proxy.listeners('error') as Array<(...args: unknown[]) => void>
            proxy.removeAllListeners('error')
            proxy.on('error', (err, req, res) => {
              const code = (err as NodeJS.ErrnoException).code
              if (code === 'ECONNREFUSED' || code === 'ECONNRESET' || code === 'EHOSTUNREACH') {
                if (res && 'writeHead' in res && !res.headersSent) {
                  res.writeHead(503, { 'Content-Type': 'application/json' })
                  res.end(
                    JSON.stringify({
                      error: {
                        code: 'backend_starting',
                        message: 'Backend is starting up, please retry in a moment.',
                      },
                    })
                  )
                }
                return
              }
              for (const fn of existing) {
                fn.call(proxy, err, req, res)
              }
            })
          })
        },
      },
    },
  },
})
