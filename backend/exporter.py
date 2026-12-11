"""Export a meeting as TXT, SRT, Markdown, JSON or DOCX (DOCX written by hand: no lxml needed).

Exports are the full raw transcript (every line, recognised text unchanged), in order of when the speech started.
JSON is the stored meeting exactly as saved."""
import io
import json
import zipfile
from xml.sax.saxutils import escape

from transcript_view import display_who, ordered


def _caps(m):
    return ordered(m["lines"])


def _line_text(l):
    star = "★ " if l.get("bookmarked") else ""
    tr = f"\n    → {l['translation']}" if l.get("translation") else ""
    return f"[{l['ts']}] {star}{display_who(l)} ({l.get('language', '?')}): {l['text']}{tr}"


def _summary_text(m):
    s = m.get("summary")
    if not s:
        return ""
    out = ["SUMMARY", s.get("summary", ""), ""]
    if s.get("decisions"):
        out += ["DECISIONS"] + [f"- {d}" for d in s["decisions"]] + [""]
    if s.get("action_items"):
        out += ["ACTION ITEMS"] + [f"- {a.get('task')}  (owner: {a.get('owner', '?')}"
                                   f"{', due: ' + a['due'] if a.get('due') else ''})" for a in s["action_items"]] + [""]
    if s.get("unclear"):
        out += ["UNCLEAR OR NOT STATED"] + [f"- {u}" for u in s["unclear"]] + [""]
    return "\n".join(out)


def header(m):
    return (f"{m.get('title', 'Meeting')}\nDate: {m['started_at'][:16].replace('T', ' ')}   "
            f"Duration: {m.get('duration', '')}   Platform: {m.get('platform') or 'n/a'}\n")


def to_txt(m):
    parts = [header(m), _summary_text(m), "TRANSCRIPT", *[_line_text(l) for l in _caps(m)]]
    return "\n".join(p for p in parts if p is not None)


def to_md(m):
    out = [f"# {m.get('title', 'Meeting')}", "",
           f"**Date:** {m['started_at'][:16].replace('T', ' ')} · **Duration:** {m.get('duration', '')} · "
           f"**Platform:** {m.get('platform') or 'n/a'}", ""]
    s = m.get("summary")
    if s:
        out += ["## Summary", s.get("summary", ""), ""]
        if s.get("decisions"):
            out += ["## Decisions"] + [f"- {d}" for d in s["decisions"]] + [""]
        if s.get("action_items"):
            out += ["## Action items"] + [f"- [ ] {a.get('task')} — **{a.get('owner', '?')}**"
                                          f"{' (due ' + a['due'] + ')' if a.get('due') else ''}"
                                          for a in s["action_items"]] + [""]
        if s.get("unclear"):
            out += ["## Unclear or not stated"] + [f"- {u}" for u in s["unclear"]] + [""]
    out += ["## Transcript", ""]
    for l in _caps(m):
        star = "⭐ " if l.get("bookmarked") else ""
        out.append(f"`{l['ts']}` {star}**{display_who(l)}:** {l['text']}" +
                   (f"  \n&nbsp;&nbsp;&nbsp;_→ {l['translation']}_" if l.get("translation") else ""))
    return "\n".join(out)


def _srt_time(sec):
    h, rem = divmod(sec, 3600)
    mi, s = divmod(rem, 60)
    return f"{int(h):02}:{int(mi):02}:{int(s):02},{int((s % 1) * 1000):03}"


def to_srt(m):
    caps = _caps(m)
    out = []
    for i, l in enumerate(caps):
        end = l.get("t_end") or (caps[i + 1]["t"] if i + 1 < len(caps) else l["t"] + 3)
        text = l.get("translation") or l["text"]
        out.append(f"{i + 1}\n{_srt_time(l['t'])} --> {_srt_time(end)}\n{display_who(l)}: {text}\n")
    return "\n".join(out)


def to_json(m):
    return json.dumps(m, indent=2, ensure_ascii=False)


def _p(text, bold=False, size=None, color=None):
    rpr = ""
    if bold or size or color:
        rpr = "<w:rPr>" + ("<w:b/>" if bold else "") + (f'<w:color w:val="{color}"/>' if color else "") + \
              (f'<w:sz w:val="{size}"/>' if size else "") + "</w:rPr>"
    return f'<w:p><w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def to_docx(m):
    body = [_p(m.get("title", "Meeting"), bold=True, size=36),
            _p(header(m).split("\n")[1], color="666666")]
    s = m.get("summary")
    if s:
        body.append(_p("Summary", bold=True, size=28))
        body.append(_p(s.get("summary", "")))
        if s.get("decisions"):
            body.append(_p("Decisions", bold=True, size=28))
            body += [_p("• " + d) for d in s["decisions"]]
        if s.get("action_items"):
            body.append(_p("Action items", bold=True, size=28))
            body += [_p(f"☐ {a.get('task')} — {a.get('owner', '?')}" + (f" (due {a['due']})" if a.get("due") else ""))
                     for a in s["action_items"]]
        if s.get("unclear"):
            body.append(_p("Unclear or not stated", bold=True, size=28))
            body += [_p("• " + u) for u in s["unclear"]]
    body.append(_p("Transcript", bold=True, size=28))
    for l in _caps(m):
        body.append(_p(("★ " if l.get("bookmarked") else "") + f"[{l['ts']}] {display_who(l)}: {l['text']}",
                       color="B45309" if l.get("bookmarked") else None))
        if l.get("translation"):
            body.append(_p("    → " + l["translation"], color="555555"))
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
           + "".join(body) + "</w:body></w:document>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/document.xml", doc)
    return buf.getvalue()


EXPORTERS = {
    "txt": (to_txt, "text/plain; charset=utf-8"),
    "md": (to_md, "text/markdown; charset=utf-8"),
    "srt": (to_srt, "application/x-subrip; charset=utf-8"),
    "json": (to_json, "application/json; charset=utf-8"),
    "docx": (to_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
}
