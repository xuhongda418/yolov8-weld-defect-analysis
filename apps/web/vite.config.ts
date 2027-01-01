import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 开发期前端跑在 5173，接口统一以 /api 开头，由这里代理到本机后端，避免跨域。
// 生产构建后的静态文件交给 odp-api 一起托管，同样走 /api/v1 前缀。
export default defineConfig({
  plugins: [vue()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: false,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
})
