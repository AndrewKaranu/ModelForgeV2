import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { URL } from 'node:url';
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

/** Match docs to this build without a network request. Source archives may not have Git metadata. */
function docsRevision() {
  // Don't accidentally take the commit of an enclosing repository for an extracted archive.
  const checkout = new URL('../../', import.meta.url);
  if (!existsSync(new URL('.git', checkout))) return null;
  try {
    const head = execFileSync('git', ['rev-parse', '--verify', 'HEAD^{commit}'], {
      cwd: checkout, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    return /^[a-f0-9]{40}$/u.test(head) ? head : null;
  } catch {
    return null;
  }
}

export default defineConfig(({ mode }) => {
  const { MODELFORGE_API_ORIGIN } = loadEnv(mode, '.', 'MODELFORGE_');

  return {
    plugins: [react(), framePolicy],
    define: { __MODELFORGE_DOCS_REVISION__: JSON.stringify(docsRevision()) },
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
