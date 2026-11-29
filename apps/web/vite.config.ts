import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  const { MODELFORGE_API_ORIGIN } = loadEnv(mode, '.', 'MODELFORGE_');

  return {
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      port: 5173,
      strictPort: true,
      // Vite's default lets pages on any loopback port read proxied responses.
      cors: false,
      proxy: {
        '/api': {
          target: MODELFORGE_API_ORIGIN || 'http://127.0.0.1:8000',
          // The controller compares the browser's Host and Origin, so Host must not be rewritten.
          changeOrigin: false,
        },
      },
    },
  };
});
