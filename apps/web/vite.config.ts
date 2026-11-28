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
      fs: { allow: ['.', '../../contracts/fixtures', '../../docs/tasks/fixtures'] },
      proxy: {
        '/api': MODELFORGE_API_ORIGIN || 'http://127.0.0.1:8000',
      },
    },
  };
});
