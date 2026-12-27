import { mapReply, plainFormula } from './replyMath';

// Include the start of a buffer: a previous sentence may already have been spoken.
const footer = /(?:^|\s)[#*_\t ]*(?:sources?|references?|ஆதாரங்கள்|ஆதாரம்|மூலங்கள்)[*_\t ]*(?:[:：][*_\t ]*|(?=\r?\n))(?=\s*[^\n]*https?:\/\/|\s*$)/i;

/** Keep evidence links in the transcript, out of the speech queue. */
export function splitSources(text: string) {
  const match = footer.exec(text);
  if (!match) return { body: text, sources: [] as string[] };
  const links = text.slice(match.index).match(/https?:\/\/[^\s<>"]+/gi) ?? [];
  const sources: string[] = [];
  for (const link of links) {
    let url = link.replace(/[.,;*\]]+$/, '');
    if (url.endsWith(')') && !url.includes('(')) url = url.slice(0, -1);
    try {
      if (new URL(url).hostname) sources.push(url);
    } catch { /* Omit incomplete links while streaming. */ }
  }
  return { body: text.slice(0, match.index).trimEnd(), sources: [...new Set(sources)] };
}

export function cleanReply(text: string, creator = ''): string {
  const { body, sources } = splitSources(text);
  const by = creator ? `created by ${creator}` : 'created by my creator';
  const reply = body
    .replace(/<think>[\s\S]*?(<\/think>|$)/g, '')
    // ponytail: Nemotron ignores persona prompts (verified against NVIDIA's API
    // directly), so rename it in the output. Swap models if this ever leaks.
    .replace(/\b(a |an )?(large )?language model (called |named )?Nemotron\b/gi, 'Ultron')
    .replace(/\bNemotron\b/gi, 'Ultron')
    .replace(/\b(a |an )?(large )?language model\b/gi, 'an Artificial Intelligence')
    .replace(/\b(trained|created|made|developed|built) by (the )?(researchers |team )?(from |at )?NVIDIA( researchers| team)?/gi, by)
    // Creator name is applied here, on this PC only; the cloud model never sees it.
    .replace(/\b(created |made |built )?by (your|my|the user's) creator\b/gi, by)
    .replace(/\bbuilt on Ultron\b/gi, by);
  return mapReply(reply,
    prose => prose.replace(/[*#`~]/g, '')
      .replace(/^\s*-{3,}\s*$/gm, ' ')
      .replace(/\[(.*?)\]\(.*?\)/g, '$1')
      .replace(/\s+/g, ' '),
    (_, _block, raw) => raw,
  ).join('')
    .trim() + (sources.length ? ' Sources: ' + sources.join(' ') : '');
}

export function speechText(text: string) {
  return mapReply(splitSources(text).body, s => s, plainFormula).join('')
    // Tamil voices can drop the entire Latin stem in e.g. internet-ல.
    .replace(/([a-zA-Z0-9])[-‐‑–—]ம்(?![\u0b80-\u0bff])/gu, '$1 உம்')
    .replace(/([a-zA-Z0-9])[-‐‑–—](?=[\u0b80-\u0bff])/gu, '$1 ')
    .replace(/\s*\[\d+(?:\s*,\s*\d+)*\](?:\(https?:\/\/[^)]*\))?/gi, '')
    .replace(/\[([^\]]+)\]\(https?:\/\/[^)]*\)/gi, '$1')
    .replace(/\s*\(https?:\/\/[^)\s]+\)/gi, '')
    .replace(/\s+/g, ' ').trim();
}

/** Hold a citation or formula until its entire span has arrived. */
export function nextSpokenSentence(pending: string) {
  const match = /^([\s\S]*?[.!?…।])\s+/.exec(pending);
  if (!match || /(?:sources?|references?|ஆதாரங்கள்|ஆதாரம்|மூலங்கள்)[*_ ]*[:：\n]|\$|\\\(|\[|https?:\/\//i.test(match[0])) return null;
  return { sentence: match[1], rest: pending.slice(match[0].length) };
}

/** Choose the voice before splitting: an English heading may precede Tamil. */
export function replyParts(text: string) {
  text = speechText(text);
  const tamil = /[\u0b80-\u0bff]/.test(text);
  const parts: { text: string; tamil: boolean }[] = [];
  const sentences = text.trim().split(/(?<=[.!?…।])\s+/u);
  // Let the first clip play while the rest of a long sentence renders.
  if (sentences[0].length > 150) {
    const first = /^(.{40,108}?[,;:])\s+(.{35,})$/u.exec(sentences[0]);
    if (first) sentences.splice(0, 1, first[1], first[2]);
  }
  for (let sentence of sentences) {
    // The speech API accepts 1,500 characters per request.
    while (sentence.length > 1500) {
      const space = sentence.lastIndexOf(' ', 1500);
      const end = space > 0 ? space : /[\uD800-\uDBFF]/.test(sentence[1499]) ? 1499 : 1500;
      parts.push({ text: sentence.slice(0, end), tamil });
      sentence = sentence.slice(end).trimStart();
    }
    if (sentence) parts.push({ text: sentence, tamil });
  }
  return parts;
}

/** A stopped node can fire 'ended' after its replacement has started. */
export function playExclusive(
  current: { current: AudioBufferSourceNode | null },
  source: AudioBufferSourceNode,
): Promise<void> {
  current.current?.stop();
  current.current = source;
  return new Promise<void>((resolve) => {
    source.onended = () => {
      source.disconnect();
      if (current.current === source) current.current = null;
      resolve();
    };
    source.start();
  });
}
