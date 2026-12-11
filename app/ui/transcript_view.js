'use strict';
// How caption lines are PRESENTED (mirror of backend/transcript_view.py): time order, source labels, short
// acknowledgements and the clean view. Nothing here changes the lines; the stored transcript stays complete.
// Loaded by index.html and bar.html (window.TV) and by the tests through Node (module.exports).
(function (root) {
  const MIC_LABEL = 'Microphone', MEETING_LABEL = 'Meeting audio', UNKNOWN_LABEL = 'Unknown source';
  // pure acknowledgements / hesitation sounds only: answers such as yes, no, okay, stop, ஆமா, இல்ல, சரி stay visible
  const FILLERS = new Set([
    'ம்', 'ம்ம்', 'ம்ம்ம்', 'உம்', 'உம்ம்', 'ஹம்', 'ஹ்ம்', 'ஹ்ம்ம்', 'ஆ', 'ஆஹ்', 'ஓ',
    'hmm', 'hm', 'hmmm', 'mm', 'mmm', 'mhm', 'uh', 'um', 'uhm', 'umm', 'er', 'erm', 'ah', 'oh', 'yeah',
  ]);
  const FILLER_MAX_WORDS = 4;
  const TOKEN = /[\p{L}\p{N}\p{M}_']+/gu;          // letters, digits and combining marks (Tamil vowel signs)

  function tokens(text) {
    return (String(text ?? '').normalize('NFC').toLowerCase().match(TOKEN) || [])
      .filter(t => t.replace(/^[_']+|[_']+$/g, '')).map(t => t.replace(/^'+|'+$/g, ''));
  }
  function isFiller(text) {
    const t = tokens(text);
    return t.length > 0 && t.length <= FILLER_MAX_WORDS && t.every(x => FILLERS.has(x));
  }
  // "You" only when the enrolled voice was recognised (voice_match); older meetings saved "You" for every mic line
  function whoLabel(l) {
    const src = l.source, spk = l.speaker ?? null;
    if (src === 'mic' && [null, 'you', 'mic'].includes(spk) && !('voice_match' in l)) return MIC_LABEL;
    if (src === 'system' && [null, 'others'].includes(spk) && [undefined, null, '', 'Others'].includes(l.who)) return MEETING_LABEL;
    if (l.who) return l.who;
    return src === 'mic' ? MIC_LABEL : src === 'system' ? MEETING_LABEL : UNKNOWN_LABEL;
  }
  // by when the speech started; lines starting together keep the order they were created in
  function sortLines(ls) {
    return ls.filter(l => (l.type ?? 'caption') === 'caption')
      .map((l, i) => [l, i]).sort((a, b) => ((+a[0].t || 0) - (+b[0].t || 0)) || ((a[0].id ?? a[1]) - (b[0].id ?? b[1])))
      .map(x => x[0]);
  }
  // Items to draw. Raw: every line. Clean: a line that fully repeats another (dup.kind 'full') is folded under it
  // (copies), and runs of bare acknowledgements become one 'fillers' item. Bookmarked / alert lines never fold.
  function buildView(ls, clean) {
    const caps = sortLines(ls);
    if (!clean) return caps.map(l => ({ kind: 'line', line: l, copies: [] }));
    const byId = new Map(caps.map(l => [l.id, l]));
    const isCopy = l => !!(l.dup && l.dup.kind === 'full' && byId.has(l.dup.of) && byId.get(l.dup.of) !== l);
    const copies = new Map();
    const shown = [];
    for (const l of caps) {
      if (isCopy(l) && !isCopy(byId.get(l.dup.of))) {
        if (!copies.has(l.dup.of)) copies.set(l.dup.of, []);
        copies.get(l.dup.of).push(l);
      } else shown.push(l);
    }
    const items = [];
    for (const l of shown) {
      const fold = isFiller(l.text) && !l.bookmarked && !(l.alerts && l.alerts.length) && !copies.has(l.id);
      const last = items[items.length - 1];
      if (fold && last && last.kind === 'fillers') last.lines.push(l);
      else if (fold) items.push({ kind: 'fillers', lines: [l] });
      else items.push({ kind: 'line', line: l, copies: copies.get(l.id) || [] });
    }
    return items;
  }
  const api = { MIC_LABEL, MEETING_LABEL, UNKNOWN_LABEL, FILLERS, FILLER_MAX_WORDS, tokens, isFiller, whoLabel, sortLines, buildView };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.TV = api;
})(typeof window !== 'undefined' ? window : globalThis);
