import { defineConfig } from '@hey-api/openapi-ts';

export default defineConfig(
  (['dataset-import', 'runs'] as const).map((api) => ({
    input: `../../contracts/${api}.openapi.json`,
    output: `../../apps/web/src/api/generated/${api}`,
    plugins: ['@hey-api/typescript', '@hey-api/client-fetch', '@hey-api/sdk'],
  })),
);
