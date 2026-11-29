import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv, type Connect, type Plugin } from 'vite';

// Stops other pages from framing the app. The controller sends the same header, which replaces
// this one on proxied responses. Vite's `headers` option skips 304s, so pages cached without the
// header could still be framed.
const forbidFraming: Connect.NextHandleFunction = (_request, response, next) => {
  response.setHeader('Content-Security-Policy', "frame-ancestors 'none'");
  next();
};

const framePolicy: Plugin = {
  name: 'modelforge-frame-policy',
  configureServer(server) { server.middlewares.use(forbidFraming); },
  configurePreviewServer(server) { server.middlewares.use(forbidFraming); },
};

export default defineConfig(({ mode }) => {
  const { MODELFORGE_API_ORIGIN } = loadEnv(mode, '.', 'MODELFORGE_');

  return {
    plugins: [react(), framePolicy],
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
