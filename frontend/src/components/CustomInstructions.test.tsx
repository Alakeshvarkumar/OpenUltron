import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, expect, it, vi } from 'vitest';
import { InstructionFields, requestInstructions, type Instructions } from './CustomInstructions';

vi.mock('../lib/api', () => ({
  getBase: () => '',
  authHeaders: (extra = {}) => ({ ...extra, 'X-Ultron-Owner': 'test' }),
}));

const settings: Instructions = {
  revision: 2,
  enabled: true,
  profile: 'தமிழ்',
  instructions: '<b>Example</b>',
  text: { enabled: false, language: 'tanglish', preferences: 'Konjam detail' },
  voice: { enabled: true, language: 'ta', preferences: 'சுருக்கமாக' },
};

afterEach(() => { vi.unstubAllGlobals(); });

it('renders independent controls, escaped profile data and all languages', () => {
  const html = renderToStaticMarkup(<InstructionFields value={settings} change={vi.fn()} />);
  expect(html.match(/type="checkbox"/g)).toHaveLength(3);
  expect(html.match(/<textarea/g)).toHaveLength(4);
  expect(html.match(/<select/g)).toHaveLength(2);
  expect(html.match(/>Tanglish</g)).toHaveLength(2);
  expect(html).toContain('சுருக்கமாக');
  expect(html).toContain('Konjam detail');
  expect(html).toContain('&lt;b&gt;Example&lt;/b&gt;');
});

it('uses the owner header and no storage cache for both reads and writes', async () => {
  const send = vi.fn(async (_url: string, _init: RequestInit) => Response.json(settings));
  vi.stubGlobal('fetch', send);
  expect(await requestInstructions('')).toEqual(settings);
  expect(await requestInstructions('', settings)).toEqual(settings);
  expect(send.mock.calls[0][1]).toMatchObject({ cache: 'no-store', method: 'GET' });
  expect(send.mock.calls[1]).toEqual(['/v1/ultron/custom-instructions', expect.objectContaining({
    cache: 'no-store', method: 'POST', body: JSON.stringify(settings),
    headers: { 'Content-Type': 'application/json', 'X-Ultron-Owner': 'test' },
  })]);
});

it('reports conflicts and forbidden reads without retrying a write', async () => {
  const send = vi.fn().mockResolvedValueOnce(new Response(null, { status: 409 }))
    .mockResolvedValueOnce(new Response(null, { status: 403 }));
  vi.stubGlobal('fetch', send);
  await expect(requestInstructions('', settings)).rejects.toThrow('changed elsewhere');
  await expect(requestInstructions('')).rejects.toThrow('Access denied');
  expect(send).toHaveBeenCalledTimes(2);
});
