import { useState } from 'react';
import type { FormEvent } from 'react';

type Receipt = { recipe_id: string; model_id: string; revision: string; status: string };

export function AddLocalRecipe({ errors, refresh }: { errors: string[]; refresh: () => void }) {
  const [id, setId] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [receipt, setReceipt] = useState<Receipt | null>(null);
  async function add(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setError('');
    setReceipt(null);
    setBusy(true);
    try {
      const result = await fetch('/api/local-recipes', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: id.trim() }), signal: AbortSignal.timeout(95_000),
      });
      const payload = await result.json();
      if (!result.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'Enter a valid Hugging Face model ID.');
      if (typeof payload.recipe_id !== 'string' || typeof payload.revision !== 'string') throw new Error('Could not confirm the recipe.');
      setReceipt(payload);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Could not add this recipe.');
    } finally {
      setBusy(false);
    }
  }

  return <section className="panel detail-panel">
    <details>
      <summary>Add a Hugging Face model</summary>
      <p>ModelForge pins a public model revision and reads its tokenizer without downloading weights or executing model code.</p>
      <form onSubmit={event => void add(event)}>
        <label htmlFor="local-model-id">Hugging Face model ID</label>
        <input id="local-model-id" placeholder="owner/model" value={id} maxLength={193}
          disabled={busy} required onChange={event => setId(event.target.value)} />
        <button className="button button-primary" type="submit" disabled={busy}>{busy ? 'Checking model…' : 'Add local recipe'}</button>
      </form>
      {error && <p role="alert">{error}</p>}
      {receipt && <div role="status">
        <p><strong>{receipt.status === 'untested' ? 'Saved as untested' : 'Recipe already exists'}.</strong> Pinned revision <code>{receipt.revision.slice(0, 12)}</code>.</p>
        <p>In the terminal used to start ModelForge, run the smoke test with the same runtime and data directory:</p>
        <p><code>modelforge recipe verify {receipt.recipe_id}</code></p>
        <p>If you started ModelForge with <code>--runtime</code> or <code>--data-dir</code>, pass those same flags.</p>
        <button className="button button-secondary" type="button" onClick={refresh}>Refresh recipes after verification</button>
      </div>}
      <p>For a gated model, accept the model’s terms on Hugging Face, sign in with <code>hf auth login</code>, and use <code>modelforge recipe setup owner/model --use-hf-token</code> in your terminal.</p>
    </details>
    {errors.length > 0 && <details><summary>Recipe warnings</summary><ul>{errors.map(text => <li key={text}>{text}</li>)}</ul></details>}
  </section>;
}
