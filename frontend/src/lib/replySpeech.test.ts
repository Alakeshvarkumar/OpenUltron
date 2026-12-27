import { describe, expect, it, vi } from 'vitest';
import { cleanReply, nextSpokenSentence, playExclusive, replyParts, splitSources } from './replySpeech';

describe('reply speech', () => {
  it('keeps English words audible before Tamil suffixes without editing displayed text', () => {
    const line = 'internet-ல இருக்கு. Worldwide-ம் Wi-Fi-க்கு support இருக்கு.';
    expect(cleanReply(line)).toBe(line);
    expect(replyParts(line).map(p => p.text)).toEqual([
      'internet ல இருக்கு.', 'Worldwide உம் Wi-Fi க்கு support இருக்கு.',
    ]);
  });
  it('starts long answers at a clause and keeps the language and remaining words', () => {
    const start = 'A long introduction with more than forty characters,';
    const text = start + ' additional words'.repeat(10) + ' தெரியும்.';
    const parts = replyParts(text);
    expect(parts[0]).toEqual({text: start, tamil: true});
    expect(parts.map(p => p.text).join(' ')).toBe(text);
    expect(parts.every(p => p.tamil)).toBe(true);
  });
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
