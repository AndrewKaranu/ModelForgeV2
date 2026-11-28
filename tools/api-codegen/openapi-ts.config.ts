import { defineConfig } from '@hey-api/openapi-ts';

export default defineConfig({
  input: '../../contracts/dataset-import.openapi.json',
  output: '../../apps/web/src/api/generated/dataset-import',
  plugins: ['@hey-api/typescript', '@hey-api/client-fetch', '@hey-api/sdk'],
});
