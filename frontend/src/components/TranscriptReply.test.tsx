import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { cleanReply, replyParts } from '../lib/replySpeech';
import { TranscriptReply } from './TranscriptReply';

const render = (text: string) => renderToStaticMarkup(<TranscriptReply text={cleanReply(text)} />);

describe('voice transcript', () => {
  it('typesets molecular counts, the arrow and Tamil labels while keeping sources clickable', () => {
    const text = String.raw`நீர் $H2O$. $$6CO2 + 6H_2O + \text{சூரிய ஒளி} \rightarrow C6H{12}O6 + 6O2$$`
      + '\nSources: https://example.org/plant_food';
    const html = render(text);
    expect(html).toContain('class="katex-display"');
    expect(html).toContain('<msub><mi>H</mi><mn>12</mn></msub>');
    expect(html).toContain('<mo>→</mo>');
    expect(html).toContain('சூரிய');
    expect(html).toContain('href="https://example.org/plant_food"');
    const speech = replyParts(text).map(p => p.text).join(' ');
    expect(speech).toContain('C6H12O6');
    expect(speech).not.toMatch(/[$\\{}]|Sources|https/);
  });

  it('handles alternate delimiters, roots, fractions, powers and subscripts', () => {
    const html = render('Solve \\(x_1 > 0\\) and \\[x_1=\\frac{-b+\\sqrt{b^2-4ac}}{2a}\\]');
    for (const element of ['msub', 'mfrac', 'msqrt', 'msup']) expect(html).toContain('<' + element + '>');
    expect(html).toContain('class="jv-equation"');
    expect(render('$\\ce{2H2 + O2 -> 2H2O}$')).toContain('class="katex"');
  });

  it('leaves prices, unsafe commands and invalid math as safe text', () => {
    expect(render('Costs $5 or $10.')).toBe('Costs $5 or $10.');
    const html = render('<script> $\\href{javascript:alert(1)}{click}$ $\\bad{<img>}$');
    expect(html).not.toMatch(/<script|<img|<a /);
  });
});
