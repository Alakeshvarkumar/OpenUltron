import { useEffect, useState } from 'react';
import { authHeaders, getBase } from '../lib/api';
import './CustomInstructions.css';

type Channel = {
  enabled: boolean;
  language: 'auto' | 'en' | 'ta' | 'tanglish';
  preferences: string;
};

export type Instructions = {
  revision: number;
  enabled: boolean;
  profile: string;
  instructions: string;
  voice: Channel;
  text: Channel;
};

export async function requestInstructions(base: string, data?: Instructions, signal?: AbortSignal): Promise<Instructions> {
  const res = await fetch(base + '/v1/ultron/custom-instructions', {
    method: data ? 'POST' : 'GET',
    headers: authHeaders(data ? { 'Content-Type': 'application/json' } : {}),
    body: data ? JSON.stringify(data) : undefined,
    cache: 'no-store',
    signal,
  });
  if (res.status === 409) throw new Error('Settings changed elsewhere. Copy any edits you want to keep, then reload.');
  if (res.status === 403) throw new Error('Access denied. Open this editor in the authorized owner window.');
  if (!res.ok) throw new Error('Could not ' + (data ? 'save' : 'load') + ' custom instructions. Try again.');
  return res.json();
}

export function InstructionFields({ value, change }: {
  value: Instructions;
  change: (value: Instructions) => void;
}) {
  return (
    <>
      <label className="ci-toggle">
        <input type="checkbox" checked={value.enabled} onChange={e => change({ ...value, enabled: e.target.checked })} />
        Use custom instructions
      </label>
      <p>Saved on this server. Enabled preferences go to the model that answers, including cloud providers. Leave out passwords and API keys.</p>
      <label>
        About you
        <textarea rows={3} maxLength={1200} value={value.profile} autoComplete="off"
          placeholder="What background or interests should Ultron consider?"
          onChange={e => change({ ...value, profile: e.target.value })} />
      </label>
      <label>
        Custom instructions
        <textarea rows={4} maxLength={1500} value={value.instructions} autoComplete="off"
          placeholder="How should Ultron respond across voice and text?"
          onChange={e => change({ ...value, instructions: e.target.value })} />
      </label>
      {(['voice', 'text'] as const).map(mode => {
        const name = mode === 'voice' ? 'Voice' : 'Text';
        const part = value[mode];
        const update = (patch: Partial<Channel>) => change({ ...value, [mode]: { ...part, ...patch } });
        return (
          <div className="ci-channel" key={mode}>
            <label className="ci-toggle">
              <input type="checkbox" checked={part.enabled} onChange={e => update({ enabled: e.target.checked })} />
              Personalize {mode} replies
            </label>
            <label>
              {name} language
              <select value={part.language} onChange={e => update({ language: e.target.value as Channel['language'] })}>
                <option value="auto">Follow my question</option>
                <option value="en">English</option>
                <option value="ta">தமிழ் (Tamil)</option>
                <option value="tanglish">Tanglish</option>
              </select>
            </label>
            <label>
              {name} response preferences
              <textarea rows={3} maxLength={800} value={part.preferences} autoComplete="off"
                placeholder={mode === 'voice' ? 'Tone, pace of explanation or length' : 'Detail, structure or formatting'}
                onChange={e => update({ preferences: e.target.value })} />
            </label>
          </div>
        );
      })}
      <p>Turning a switch off keeps your edits. Changes apply to the next reply. Action confirmations stay unchanged.</p>
    </>
  );
}

export function CustomInstructions({ base = getBase() }: { base?: string }) {
  const [form, setForm] = useState<Instructions>();
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);

  useEffect(() => {
    const abort = new AbortController();
    setError('');
    setSaved(false);
    setForm(undefined);
    setDirty(false);
    requestInstructions(base, undefined, abort.signal)
      .then(data => { if (!abort.signal.aborted) setForm(data); })
      .catch(err => { if (!abort.signal.aborted) setError(err.message); });
    return () => abort.abort();
  }, [base, reload]);

  async function save() {
    if (!form || saving) return;
    setSaving(true);
    setError('');
    try {
      setForm(await requestInstructions(base, form));
      setDirty(false);
      setSaved(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save settings.');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="ci-editor ph-no-capture ph-mask">
      {form ? (
        <fieldset disabled={saving}>
          <InstructionFields value={form} change={next => {
            setForm(next);
            setDirty(true);
            setSaved(false);
          }} />
          <div className="ci-actions">
            <button type="button" disabled={!dirty} onClick={save}>{saving ? 'Saving…' : 'Save changes'}</button>
            <span role="status">{saved ? 'Saved' : dirty && !saving ? 'Unsaved changes' : ''}</span>
          </div>
        </fieldset>
      ) : !error && <span role="status">Loading preferences…</span>}
      {error && <div role="alert">{error} <button type="button" disabled={saving} onClick={() => setReload(n => n + 1)}>Reload</button></div>}
    </div>
  );
}
