import {
  downloadDatasetVersionRejections,
  downloadImportRejections,
} from './generated/dataset-import';

type ReportOptions<Operation extends (options: never) => unknown> = Omit<
  Parameters<Operation>[0],
  'parseAs' | 'responseStyle' | 'throwOnError'
>;

export async function readImportRejections(
  options: ReportOptions<typeof downloadImportRejections>,
) {
  const response = await downloadImportRejections({
    ...options,
    parseAs: 'blob',
    responseStyle: 'fields',
    throwOnError: false,
  });
  if (response.error !== undefined) return response;
  return { ...response, data: await response.data.text() };
}

export async function readDatasetVersionRejections(
  options: ReportOptions<typeof downloadDatasetVersionRejections>,
) {
  const response = await downloadDatasetVersionRejections({
    ...options,
    parseAs: 'blob',
    responseStyle: 'fields',
    throwOnError: false,
  });
  if (response.error !== undefined) return response;
  return { ...response, data: await response.data.text() };
}
