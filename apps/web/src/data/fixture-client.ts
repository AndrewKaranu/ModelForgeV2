import fixture from '../../../../contracts/fixtures/dataset-import.json';
import mixedReport from '../../../../contracts/fixtures/rejected-rows.jsonl?raw';
import alpacaSource from '../../../../docs/tasks/fixtures/mf-001b-legacy-alpaca.jsonl?raw';
import mixedSource from '../../../../docs/tasks/fixtures/mf-001b-mixed-conversations.jsonl?raw';
import type {
  BodyStartDatasetImport,
  ConversationRow,
  DatasetManifest,
  ImportFailure,
  ImportRowsPage,
  PublishImportRequest,
  RejectedRow,
} from '../api/generated/dataset-import';
import { createClient } from '../api/generated/dataset-import/client';

const files = {
  messages: {
    name: fixture.ready.source.filename,
    label: 'Messages JSONL',
    description: 'Multi-turn messages and a linked tool call',
    format: 'messages_jsonl',
    content: mixedSource,
  },
  alpaca: {
    name: 'mf-001b-legacy-alpaca.jsonl',
    label: 'Alpaca JSONL',
    description: 'Instruction, optional context, and response',
    format: 'alpaca_jsonl',
    content: alpacaSource,
  },
} as const;

type SampleId = keyof typeof files;
export const sampleFiles = Object.entries(files).map(([id, sample]) => ({ id: id as SampleId, ...sample }));
export const formatLabels = { messages_jsonl: 'Messages JSONL', alpaca_jsonl: 'Alpaca JSONL' };

type FixtureData = {
  manifest: DatasetManifest;
  accepted: ConversationRow[];
  rejected: RejectedRow[];
  report: string;
};

const mixed: FixtureData = {
  manifest: fixture.publishedVersion as DatasetManifest,
  accepted: fixture.versionRows.rows as ConversationRow[],
  rejected: fixture.rejectedPage.rows.map(({ row }) => row) as RejectedRow[],
  report: mixedReport,
};

function jsonLines(rows: unknown[]) {
  return rows.map(row => JSON.stringify(row) + '\n').join('');
}

async function artifact(text: string) {
  const bytes = new TextEncoder().encode(text);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return {
    sha256: Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join(''),
    size_bytes: bytes.length,
  };
}

async function alpacaFixture(): Promise<FixtureData> {
  const source = files.alpaca;
  const lines = source.content.trimEnd().split('\n');
  const accepted = lines.slice(0, 2).map((line, index): ConversationRow => {
    const { instruction, input, output } = JSON.parse(line) as { instruction: string; input: string; output: string };
    return {
      row_id: `alpaca-${index + 1}`,
      source: { source_id: 'alpaca-source', line_number: index + 1 },
      messages: [
        { role: 'user', content: input ? `${instruction}\n\n${input}` : instruction },
        { role: 'assistant', content: output, tool_calls: [] },
      ],
      tools: [],
    };
  });
  const rejected: RejectedRow[] = [{
    source: { source_id: 'alpaca-source', line_number: 3 },
    issues: [{
      code: 'missing_assistant_response',
      message: 'This row needs a non-empty output.',
      field_path: ['output'],
    }],
    raw_text: lines[2],
  }];
  const report = jsonLines(rejected);
  const [original, shard, rejections] = await Promise.all([
    artifact(source.content), artifact(jsonLines(accepted)), artifact(report),
  ]);

  return {
    accepted, rejected, report,
    manifest: {
      ...mixed.manifest,
      sources: [{ source_id: 'alpaca-source', filename: source.name, format: source.format, artifact: original }],
      validation: { total_rows: 3, accepted_rows: 2, rejected_rows: 1 },
      shards: [{ artifact: shard, row_count: 2 }],
      rejection_report: rejections,
    },
  };
}

type Staged = {
  filename: string;
  expiresAt: string;
  state: 'pending' | 'polled' | 'ready';
  data: FixtureData;
} | { error: ImportFailure };

type Saved = {
  importId: string;
  key: string;
  body: PublishImportRequest;
  manifest: DatasetManifest;
  rows: ConversationRow[];
  report: string;
};

const storageKey = 'modelforge.fixture-datasets.v1';

function page<T>(values: T[], query: URLSearchParams) {
  const offset = Number(query.get('offset') ?? 0);
  const limit = Number(query.get('limit') ?? 50);
  return {
    values: values.slice(offset, offset + limit),
    next_offset: offset + limit < values.length ? offset + limit : null,
  };
}

const error = (status: number, code: string, message: string) => Response.json({ code, message }, { status });
const report = (text: string) => new Response(text, { headers: { 'Content-Type': 'application/x-ndjson' } });

export function createFixtureClient(storage: Pick<Storage, 'getItem' | 'setItem'>, failFirstSave = false) {
  const staged = new Map<string, Staged>();
  const fail = new Set<string>();
  const fixtureData = (sample: SampleId) => sample === 'messages' ? Promise.resolve(mixed) : alpacaFixture();

  function savedVersions(): Saved[] {
    const stored: unknown = JSON.parse(storage.getItem(storageKey) ?? '[]');
    return Array.isArray(stored) ? stored : [];
  }

  async function start(request: Request) {
    const form = await request.formData();
    const file = form.get('file');
    const hint = form.get('format_hint') as BodyStartDatasetImport['format_hint'] | null;
    if (!(file instanceof File)) return error(422, 'invalid_request', 'Choose a sample file.');

    const possible = sampleFiles.filter(sample => new TextEncoder().encode(sample.content).length === file.size);
    const content = possible.length ? await file.text() : null;
    const sample = possible.find(candidate => candidate.content === content);
    const id = crypto.randomUUID();
    if (!sample) {
      staged.set(id, {
        error: { code: file.size ? 'unsupported_format' : 'empty_file', message: file.size
          ? 'Choose one of the sample files to continue in fixture mode.'
          : 'This file is empty. Choose a sample file.' },
      });
    } else if (hint && hint !== 'auto' && hint !== sample.format) {
      staged.set(id, {
        error: { code: 'unsupported_format', message: `Choose ${sample.label} or Auto-detect and validate again.` },
      });
    } else {
      staged.set(id, {
        filename: file.name, data: await fixtureData(sample.id), state: 'pending',
        expiresAt: new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString(),
      });
    }
    return Response.json({ state: 'validating', import_id: id }, { status: 202 });
  }

  async function publish(request: Request, id: string, current: Staged | undefined) {
    const key = request.headers.get('Idempotency-Key');
    const body = await request.json() as PublishImportRequest;
    if (!key || !body.name?.trim()) return error(422, 'invalid_request', 'Enter a dataset name.');
    const saved = savedVersions();
    const original = saved.find(version => version.key === key);
    if (original) {
      const matches = original.importId === id && original.body.name === body.name
        && Boolean(original.body.allow_excluded_rows) === Boolean(body.allow_excluded_rows);
      return matches ? Response.json(original.manifest, { status: 201 })
        : Response.json(fixture.idempotencyConflict, { status: 409 });
    }
    const previous = saved.find(version => version.importId === id);
    if (previous) {
      return Response.json({
        ...fixture.alreadyPublished,
        dataset_id: previous.manifest.dataset_id,
        version_id: previous.manifest.version_id,
      }, { status: 409 });
    }
    if (!current) return error(404, 'import_not_found', 'Choose a sample to start a new import.');
    if ('error' in current || current.state !== 'ready') return error(409, 'import_not_ready', 'Finish validation first.');
    if (Date.parse(current.expiresAt) <= Date.now()) return error(410, 'import_expired', 'Validate the sample again.');
    if (current.data.rejected.length && !body.allow_excluded_rows) {
      return Response.json(fixture.confirmExclusion, { status: 409 });
    }
    if (failFirstSave && !fail.has(id)) {
      fail.add(id);
      return Response.json(fixture.saveFailed, { status: 503 });
    }
    const manifest: DatasetManifest = {
      ...current.data.manifest, dataset_id: crypto.randomUUID(), version_id: crypto.randomUUID(),
      name: body.name, created_at: new Date().toISOString(),
      sources: [{ ...current.data.manifest.sources[0], filename: current.filename }],
    };
    const version: Saved = {
      importId: id, key, body, manifest, rows: current.data.accepted, report: current.data.report,
    };
    storage.setItem(storageKey, JSON.stringify([version, ...saved]));
    return Response.json(manifest, { status: 201 });
  }

  return createClient({
    baseUrl: 'http://fixtures.local',
    fetch: async (input, init) => {
      const request = input instanceof Request ? input : new Request(input, init);
      request.signal.throwIfAborted();
      const { pathname, searchParams } = new URL(request.url);
      const [, , , segment, id, action, artifactKind] = pathname.split('/').map(decodeURIComponent);
      if (segment === 'imports') {
        if (!id && request.method === 'POST') return start(request);
        const current = staged.get(id);
        if (action === 'publish' && request.method === 'POST') return publish(request, id, current);
        if (!current) return error(404, 'import_not_found', 'Choose a sample to start a new import.');
        if ('error' in current) {
          return action ? error(409, 'import_not_ready', 'Choose a valid sample and try again.')
            : Response.json({ state: 'failed', import_id: id, error: current.error });
        }
        if (Date.parse(current.expiresAt) <= Date.now()) return error(410, 'import_expired', 'Validate the sample again.');
        if (!action) {
          if (current.state === 'pending') {
            current.state = 'polled';
            return Response.json({ state: 'validating', import_id: id });
          }
          current.state = 'ready';
          return Response.json({
            state: 'ready', import_id: id, expires_at: current.expiresAt,
            source: { ...current.data.manifest.sources[0], filename: current.filename },
            validation: current.data.manifest.validation,
          });
        }
        if (current.state !== 'ready') return error(409, 'import_not_ready', 'Finish validation first.');
        if (action === 'rejections') return report(current.data.report);
        if (action !== 'rows') return error(404, 'import_not_found', 'This fixture operation is unavailable.');
        const rows: ImportRowsPage['rows'] = [
          ...current.data.accepted.map(row => ({ status: 'accepted' as const, row })),
          ...current.data.rejected.map(row => ({ status: 'rejected' as const, row })),
        ];
        const status = searchParams.get('status') ?? 'all';
        rows.sort((a, b) => a.row.source.line_number - b.row.source.line_number);
        const result = page(rows.filter(row => status === 'all' || row.status === status), searchParams);
        return Response.json({ rows: result.values, next_offset: result.next_offset });
      }

      const saved = savedVersions();
      if (!segment) {
        const result = page(saved.map(({ manifest }) => ({
          dataset_id: manifest.dataset_id, name: manifest.name, latest_version_id: manifest.version_id,
        })), searchParams);
        return Response.json({ datasets: result.values, next_offset: result.next_offset });
      }
      const version = saved.find(({ manifest }) => manifest.dataset_id === segment && manifest.version_id === action);
      if (id !== 'versions' || !version) {
        return error(404, 'dataset_version_not_found', 'This saved version is unavailable in this browser.');
      }
      if (!artifactKind) return Response.json(version.manifest);
      if (artifactKind === 'rejections') return report(version.report);
      if (artifactKind !== 'rows') return error(404, 'dataset_version_not_found', 'This fixture operation is unavailable.');
      const result = page(version.rows, searchParams);
      return Response.json({ rows: result.values, next_offset: result.next_offset });
    },
  });
}
