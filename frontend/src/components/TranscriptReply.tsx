import { memo, type ReactNode } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import 'katex/contrib/mhchem';
import { mapReply, normalizeFormula, plainFormula } from '../lib/replyMath';
import { splitSources } from '../lib/replySpeech';

function equation(tex: string, block: boolean) {
  try {
    const html = katex.renderToString(normalizeFormula(tex), {
      displayMode: block, trust: false, strict: 'ignore', maxExpand: 400, maxSize: 10,
    });
    // Only the output of KaTeX goes through this sink. Prose stays React text.
    return <span className={block ? 'jv-equation' : 'jv-inline-math'} dangerouslySetInnerHTML={{ __html: html }} />;
  } catch {
    return plainFormula(tex);
  }
}

export const TranscriptReply = memo(function TranscriptReply({ text }: { text: string }) {
  const { body, sources } = splitSources(text);
  const parts = mapReply<ReactNode>(body, s => s, equation);
  return <>{parts.map((part, i) => typeof part === 'string' ? part : <span key={i}>{part}</span>)}
    {sources.length > 0 && <span className="jv-sources">Sources
      {sources.map(url => <a key={url} href={url} target="_blank" rel="noopener noreferrer">{url}</a>)}
    </span>}
  </>;
});
