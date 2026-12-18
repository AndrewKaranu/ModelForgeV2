import type { RemoteSourceProvenance } from '../api/generated/dataset-import';

export function RemoteSourceDetails({ source }: { source: RemoteSourceProvenance }) {
  return (
    <p className="source-provenance">
      {source.provider === 'hugging_face' ? 'Hugging Face' : 'Kaggle'}: <strong>{source.dataset_id}</strong>
      {' · Revision '}<code>{source.revision}</code>
      {source.file_path
        ? <> · File <code>{source.file_path}</code></>
        : <> · <strong>{source.config}/{source.split}</strong> · Sample of {source.length} rows starting at {source.offset} (zero-based)</>}
    </p>
  );
}
