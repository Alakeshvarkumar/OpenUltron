import { describe, expect, it, vi } from 'vitest';
import { nextSpokenSentence, playExclusive, replyParts, splitSources } from './replySpeech';

describe('reply speech', () => {
  it('never queues links even when the heading arrives after an already spoken sentence', () => {
    for (const footer of ['Sources: ', '**References:**\n- ', 'ஆதாரங்கள்： ', 'Sources\n']) {
      const reply = 'It opens at nine.\n' + footer + 'https://example.org/a https://example.org/b';
      for (let i = 0; i <= reply.length; i++) {
        const spoken: string[] = [];
        let pending = '';
        for (const chunk of [reply.slice(0, i), reply.slice(i)]) {
          pending += chunk;
          for (let next; (next = nextSpokenSentence(pending));) {
            spoken.push(next.sentence);
            pending = next.rest;
          }
        }
        spoken.push(...replyParts(pending).map(p => p.text));
        expect(spoken).toEqual(['It opens at nine.']);
      }
    }
    expect(replyParts('Sources: https://example.org')).toEqual([]);
    expect(replyParts('Energy sources:\nsolar and wind.')[0].text).toBe('Energy sources: solar and wind.');
    expect(replyParts('Open daily [1]. [2](https://example.org)')).toEqual([{text: 'Open daily.', tamil: false}]);
  });
  it('displays evidence links without reading URLs aloud', () => {
    const text = 'It opens at nine.\nSources: https://example.org/open_hours https://example.org/info';
    expect(splitSources(text).sources).toHaveLength(2);
    expect(replyParts(text)).toEqual([{ text: 'It opens at nine.', tamil: false }]);
    expect(splitSources('test Sources: javascript:other').sources).toEqual([]);
  });
  it('uses one Tamil voice across headings and resets for the next English reply', () => {
    const reply = replyParts('Parenchyma. இது மென்மையான திசு. Collenchyma. இது ஆதரவு தரும்.');
    expect(reply.map((part) => part.tamil)).toEqual([true, true, true, true]);
    expect(replyParts('Hello! How are you?').map((part) => part.tamil)).toEqual([false, false]);
  });

  it('keeps the end of a long answer without switching narrator', () => {
    const text = 'Biology '.repeat(250) + 'தெரியும்.';
    const parts = replyParts(text);
    expect(parts.every((part) => part.tamil && part.text.length <= 1500)).toBe(true);
    expect(parts.map((part) => part.text).join(' ')).toBe(text);
  });

  it('stops old audio before starting new audio, even with a late ended callback', async () => {
    const events: string[] = [];
    const node = (id: string) => ({
      start: () => events.push('start ' + id),
      stop: () => events.push('stop ' + id),
      disconnect: vi.fn(),
    }) as unknown as AudioBufferSourceNode;
    const slot = { current: null as AudioBufferSourceNode | null };
    const en = node('en'), ta = node('ta');
    const first = playExclusive(slot, en);
    const next = playExclusive(slot, ta);
    expect(events).toEqual(['start en', 'stop en', 'start ta']);
    en.onended!(new Event('ended'));
    await first;
    expect(slot.current).toBe(ta);
    ta.onended!(new Event('ended'));
    await next;
    expect(slot.current).toBeNull();
  });
});
