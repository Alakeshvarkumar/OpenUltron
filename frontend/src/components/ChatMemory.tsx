import { useEffect, useState } from 'react';
import { authHeaders, getBase } from '../lib/api';
import './ChatMemory.css';

type Item = { id: number; ts: number; text: string; source: 'voice' | 'text' | 'history' | 'fact' | 'local_fact' | 'local_text' | 'local_voice' };
const kind = (item?: Item) => item?.source === 'local_fact' ? 'local_fact' : !item || item.source === 'fact' ? 'fact' : 'chat';
type Snapshot = { enabled: boolean; total: number; chats: number; items: Item[] };
const labels = {
  voice: 'Voice', text: 'Text', history: 'Older chat', fact: 'Saved fact',
  local_voice: 'Local-only voice', local_text: 'Local-only text', local_fact: 'Local-only saved fact',
};
const warnings = {
  delete: 'Delete this memory? The original chat will stay in history.',
  clear: 'Clear all indexed chats? Saved facts and the original chat history will stay.',
  import: 'Index your messages from earlier chat history? Imports can include offline messages and previously removed entries. Matches may go to your answer model when memory is on.',
};

export function ChatMemory({ base = getBase() }: { base?: string }) {
  const [data, setData] = useState<Snapshot>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [status, setStatus] = useState('');
  const [query, setQuery] = useState('');
  const [offset, setOffset] = useState(0);
  const [draft, setDraft] = useState('');
  const [editing, setEditing] = useState<Item>();
  const [confirm, setConfirm] = useState<{action: keyof typeof warnings; item?: Item}>();

  async function request(action = '', item?: Item, start = 0, signal?: AbortSignal) {
    setBusy(true);
    setError('');
    setStatus('');
    const url = base + '/v1/ultron/memory';
    try {
      const res = await fetch(action ? url : url + '?' + new URLSearchParams({search: query, offset: String(start)}), {
        method: action ? 'POST' : 'GET', cache: 'no-store', signal,
        headers: authHeaders(action ? {'Content-Type': 'application/json'} : {}),
        body: action ? JSON.stringify({
          action, id: item?.id, ts: item?.ts, kind: kind(item),
          text: action === 'edit' || action === 'add' ? draft : undefined,
        }) : undefined,
      });
      if (signal?.aborted) return;
      if (res.status === 403) {
        setData(undefined);
        throw new Error('Open memory on the authorized owner PC.');
      }
      const next = await res.json();
      if (signal?.aborted) return;
      if (!res.ok || !Array.isArray(next.items)) {
        throw new Error(typeof next.detail === 'string' ? next.detail : 'Cannot load local memory.');
      }
      setData(next);
      setOffset(start);
      setConfirm(undefined);
      if (action === 'add' || action === 'edit' || action === 'delete' || action === 'clear') {
        setEditing(undefined);
        setDraft('');
      }
      if (action) {
        setQuery('');
        setStatus('Saved on this PC.');
      }
    } catch (e) {
      if (!signal?.aborted) setError(e instanceof Error ? e.message : 'Memory unavailable.');
    } finally {
      if (!signal?.aborted) setBusy(false);
    }
  }

  useEffect(() => {
    const abort = new AbortController();
    setData(undefined);
    void request('', undefined, 0, abort.signal);
    return () => abort.abort();
  }, [base]);

  useEffect(() => {
    const refresh = () => { if (!busy && !editing && !confirm) void request('', undefined, offset); };
    window.addEventListener('ultron-memory-changed', refresh);
    return () => window.removeEventListener('ultron-memory-changed', refresh);
  });

  return <div className="chat-memory ph-no-capture ph-mask">
    {data && <fieldset disabled={busy}>
      <label className="cm-switch">
        <input type="checkbox" checked={data.enabled} onChange={() => request(data.enabled ? 'disable' : 'enable')} />
        Long-term voice and text memory
      </label>
      <p>When on, Ultron indexes your messages from ordinary conversations on this PC. Relevant excerpts may go to your answer model, including a cloud provider. Keep sensitive details out.</p>
      <p>Turning this off pauses indexing and chat recall. Explicit saved facts and original chat history are separate.</p>
      <p>Say or type “Remember this”, “இதை மெமரில அப்டேட் பண்ணிக்கோ” or “Idha nyabagam vechuko”. Review the fact, then say “confirm action”, “உறுதி செய்” or “urudhi sei”. You can also update or forget a saved fact.</p>
      <div className="cm-row">
        <button type="button" onClick={() => setConfirm({action: 'import'})}>Import older chats</button>
        <button type="button" disabled={!data.chats} onClick={() => setConfirm({action: 'clear'})}>Clear indexed chats ({data.chats})</button>
      </div>
      {confirm && <div className="cm-confirm">
        <p>{warnings[confirm.action]}</p>
        {confirm.item && <p>{confirm.item.text}</p>}
        <div className="cm-row">
          <button type="button" onClick={() => request(confirm.action, confirm.item)}>Confirm {confirm.action}</button>
          <button type="button" onClick={() => setConfirm(undefined)}>Cancel</button>
        </div>
      </div>}
      <label>{editing ? 'Edit memory' : 'New saved fact'}
        <textarea rows={2} autoComplete="off" maxLength={kind(editing) === 'chat' ? 2000 : 300}
          value={draft} onChange={e => setDraft(e.target.value)} placeholder="A preference or project detail" />
      </label>
      <div className="cm-row">
        <button type="button" disabled={!draft.trim()} onClick={() => request(editing ? 'edit' : 'add', editing)}>
          {editing ? 'Save memory' : 'Add fact'}
        </button>
        {editing && <button type="button" onClick={() => { setEditing(undefined); setDraft(''); }}>Cancel edit</button>}
      </div>
      <div className="cm-row">
        <input type="search" aria-label="Search memories" placeholder="Search memories" maxLength={120}
          value={query} onChange={e => setQuery(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); void request(); } }} />
        <button type="button" onClick={() => request()}>Search</button>
      </div>
      <span role="status">{status} {data.total} {data.total === 1 ? 'memory' : 'memories'}</span>
      <div className="cm-list">
        {data.items.map(item => <article key={item.source + item.id}>
          <small>{labels[item.source]} · {new Date(item.ts * 1000).toLocaleDateString()}</small>
          <div>{item.text}</div>
          <div className="cm-row">
            <button type="button" onClick={() => { setEditing(item); setDraft(item.text); setConfirm(undefined); }}>Edit</button>
            <button type="button" onClick={() => setConfirm({action: 'delete', item})}>Delete</button>
          </div>
        </article>)}
      </div>
      {data.total > 30 && <div className="cm-row">
        <button type="button" disabled={!offset} onClick={() => request('', undefined, offset - 30)}>Previous</button>
        <button type="button" disabled={offset + 30 >= data.total} onClick={() => request('', undefined, offset + 30)}>Next</button>
      </div>}
    </fieldset>}
    {!data && busy && <p>Loading local memory…</p>}
    {error && <div role="alert">{error} <button type="button" onClick={() => request()}>Reload</button></div>}
  </div>;
}
