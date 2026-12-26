// Keep the same boundaries for rendering, transcript cleanup and narration.
const formula = /\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$\$([\s\S]+?)\$\$|(?<![\\$])\$(?![\s$])([^$\n]+?)(?<![\s\\])\$(?![\d$])/g;

export function mapReply<T>(text: string, prose: (s: string) => T, math: (tex: string, block: boolean, raw: string) => T): T[] {
  const parts: T[] = [];
  let start = 0;
  for (const m of text.matchAll(formula)) {
    const i = m.index!;
    if (i > start) parts.push(prose(text.slice(start, i)));
    parts.push(math((m[1] ?? m[2] ?? m[3] ?? m[4]).trim(), !!(m[1] || m[3]), m[0]));
    start = i + m[0].length;
  }
  if (start < text.length) parts.push(prose(text.slice(start)));
  return parts;
}

// Some models omit the underscore in molecular counts, e.g. C6H{12}O6.
// Limit repairs to molecular terms; leave ordinary variables and explicit TeX alone.
export function normalizeFormula(tex: string) {
  return tex.replace(/\\(?:ce|text|mathrm)\{[^{}]*\}|(?<![a-zA-Z\\])(?:[A-Z][a-z]?(?:_?(?:\{\d+\}|\d+))?)+(?![a-zA-Z])/g, term => {
    if (term.startsWith('\\') || !/\d/.test(term)) return term;
    if (!/[A-Z].*[A-Z]/.test(term) && !/^(?:H|O|N|F|Cl|Br|I)[23]$/.test(term)) return term;
    return term.replace(/([A-Za-z])(?:\{(\d+)\}|(\d+))/g, (_, atom, a, b) => atom + '_{' + (a ?? b) + '}');
  });
}

export function plainFormula(tex: string) {
  return tex
    .replace(/\\(?:d?frac|tfrac)\{([^{}]+)\}\{([^{}]+)\}/g, '($1)/($2)')
    .replace(/\\sqrt\{([^{}]+)\}/g, '√($1)')
    .replace(/\\(?:text|mathrm|ce|left|right)\b/g, '')
    .replace(/\\(?:longrightarrow|rightarrow|to)\b/g, ' → ')
    .replace(/\\(?:cdot|times)\b/g, ' × ')
    .replace(/\\div\b/g, ' ÷ ')
    .replace(/\\pm\b/g, ' ± ')
    .replace(/\\pi\b/g, 'π')
    .replace(/\\[,;! ]/g, ' ')
    .replace(/\\([a-z]+)/gi, ' $1 ')
    .replace(/[{}_]/g, '');
}
