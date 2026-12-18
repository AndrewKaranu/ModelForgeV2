import type { ColumnMapping, SourceInspection } from '../api/generated/dataset-import';

export const sourceFormats = { jsonl: 'JSONL', json_array: 'JSON array', csv: 'CSV', tsv: 'TSV' };
type Key = Exclude<keyof ColumnMapping, 'container'>;
const labels = { prompt: 'User prompt', response: 'Assistant response', context: 'Context', system: 'System', messages: 'Messages' };

export function suggestColumns({ container, columns }: SourceInspection): ColumnMapping {
  // Never pick between competing aliases. Keep the original spelling for the controller.
  function only(...names: string[]) {
    const found = columns.filter(key => names.includes(key.toLowerCase().trim()));
    return found.length === 1 ? found[0] : undefined;
  }
  const messages = only('messages', 'conversations', 'chat');
  if (messages) return { container, messages };
  const prompts = ['instruction', 'prompt', 'question', 'query', 'user'];
  const hasPrompt = columns.some(key => prompts.includes(key.trim().toLowerCase()));
  const prompt = hasPrompt ? only(...prompts) : only('input');
  const response = only('response', 'output', 'answer', 'completion', 'assistant', 'reply');
  return {
    container, prompt,
    response, context: hasPrompt ? only('input', 'context') : only('context'), system: only('system', 'system_prompt'),
  };
}

export function mappingError(plan: ColumnMapping) {
  if (plan.messages != null) return plan.messages ? '' : 'Choose a column containing conversations.';
  if (!plan.prompt || !plan.response) return 'Choose a user prompt and an assistant response. Missing answers are never generated.';
  const names = [plan.prompt, plan.response, plan.system, plan.context].filter(Boolean);
  return names.length === new Set(names).size ? '' : 'Choose a different column for each field.';
}

export function describeMapping(plan: ColumnMapping) {
  const parts = (['messages', 'system', 'prompt', 'context', 'response'] as const)
    .filter(key => plan[key]).map(key => `${plan[key]} → ${labels[key]}`);
  return [sourceFormats[plan.container], ...parts].join(' · ');
}

export function ColumnPicker({ plan, columns, disabled, onChange }: {
  plan: ColumnMapping; columns: string[]; disabled: boolean; onChange: (plan: ColumnMapping) => void;
}) {
  const chat = plan.messages != null;
  const fields: Key[] = chat ? ['messages'] : ['prompt', 'response', 'context', 'system'];
  const unused = columns.filter(name => !(chat && name === 'tools') && !fields.some(key => plan[key] === name));
  const error = mappingError(plan);
  return (
    <fieldset className="column-picker" disabled={disabled}>
      <legend>Map columns · {sourceFormats[plan.container]}</legend>
      <div className="column-fields">
        <label className="field">Row layout
          <select value={chat ? 'messages' : 'pairs'} onChange={event => {
            onChange(event.target.value === 'messages'
              ? { container: plan.container, messages: '' }
              : { container: plan.container });
          }}>
            <option value="pairs">Prompt and response</option>
            <option value="messages">Conversation list</option>
          </select>
        </label>
        {fields.map(key => {
          const optional = key === 'context' || key === 'system';
          return <label className="field" key={key}>{labels[key]}{optional && ' (optional)'}
            <select value={plan[key] ?? ''} onChange={event => {
              const value = event.target.value;
              onChange({ ...plan, [key]: value || (key === 'messages' ? '' : undefined) });
            }}>
              <option value="">{optional ? 'Not used' : 'Choose a column'}</option>
              {columns.map(name => <option key={name} value={name}>{name}</option>)}
            </select>
          </label>;
        })}
      </div>
      <p className="support-text">{error || (chat
        ? 'Each cell needs a list of role/content or from/value turns. Tools are preserved when supplied.'
        : 'Context follows the user prompt. Blank prompts and answers are flagged during validation.')}</p>
      {!!unused.length && <p className="support-text">Kept in the original file, not mapped to messages: {unused.join(', ')}.</p>}
      {plan.container === 'json_array' && <p className="support-text">For JSON arrays, line numbers refer to the item position, starting at 1.</p>}
    </fieldset>
  );
}
