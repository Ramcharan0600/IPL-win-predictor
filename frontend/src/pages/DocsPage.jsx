import { Fragment, useEffect, useMemo, useState } from "react";
import { getDocumentation } from "../api.js";

// --- a small Markdown renderer: headings, paragraphs, lists, tables, code blocks, quotes, bold / inline code ---
const slug = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
function inline(text) {
  const out = []; const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g; let last = 0, m, i = 0;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const t = m[0];
    out.push(t.startsWith("**") ? <b key={i++}>{t.slice(2, -2)}</b> : t.startsWith("`") ? <code key={i++}>{t.slice(1, -1)}</code> : <i key={i++}>{t.slice(1, -1)}</i>);
    last = m.index + t.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}
function parse(md) {
  const lines = md.replace(/\r/g, "").split("\n"); const blocks = []; let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    if (l.startsWith("```")) { const code = []; i++; while (i < lines.length && !lines[i].startsWith("```")) code.push(lines[i++]); i++; blocks.push({ t: "code", v: code.join("\n") }); continue; }
    if (/^---+$/.test(l.trim())) { blocks.push({ t: "hr" }); i++; continue; }
    const h = l.match(/^(#{1,4})\s+(.*)$/); if (h) { blocks.push({ t: "h", n: h[1].length, v: h[2] }); i++; continue; }
    if (l.startsWith("|")) { const rows = []; while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]); blocks.push({ t: "table", v: rows }); continue; }
    if (l.startsWith(">")) { const q = []; while (i < lines.length && lines[i].startsWith(">")) q.push(lines[i++].replace(/^>\s?/, "")); blocks.push({ t: "quote", v: q.join(" ") }); continue; }
    if (/^\s*[-*]\s+/.test(l) || /^\s*\d+\.\s+/.test(l)) {
      const ordered = /^\s*\d+\./.test(l); const items = [];
      while (i < lines.length && (/^\s*[-*]\s+/.test(lines[i]) || /^\s*\d+\.\s+/.test(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && items.length))) {
        if (/^\s{2,}\S/.test(lines[i]) && !/^\s*([-*]|\d+\.)\s+/.test(lines[i])) items[items.length - 1] += " " + lines[i].trim(); else items.push(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""));
        i++;
      }
      blocks.push({ t: ordered ? "ol" : "ul", v: items }); continue;
    }
    const p = []; while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|\||>|---+$|\s*[-*]\s+|\s*\d+\.\s+)/.test(lines[i])) p.push(lines[i++]);
    blocks.push({ t: "p", v: p.join(" ") });
  }
  return blocks;
}
const cells = (row) => row.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function Block({ b }) {
  switch (b.t) {
    case "h": { const T = `h${Math.min(b.n + 1, 4)}`; return <T id={slug(b.v)} className={`doc-h doc-h${b.n}`}>{inline(b.v)}</T>; }
    case "p": return <p>{inline(b.v)}</p>;
    case "ul": return <ul>{b.v.map((x, k) => <li key={k}>{inline(x)}</li>)}</ul>;
    case "ol": return <ol>{b.v.map((x, k) => <li key={k}>{inline(x)}</li>)}</ol>;
    case "quote": return <blockquote>{inline(b.v)}</blockquote>;
    case "hr": return <hr />;
    case "code": return <pre><code>{b.v}</code></pre>;
    case "table": {
      const [head, , ...body] = b.v;
      return (<div className="doc-table"><table className="left"><thead><tr>{cells(head).map((c, k) => <th key={k}>{inline(c)}</th>)}</tr></thead>
        <tbody>{body.map((r, k) => <tr key={k}>{cells(r).map((c, j) => <td key={j}>{inline(c)}</td>)}</tr>)}</tbody></table></div>);
    }
    default: return null;
  }
}

export default function DocsPage() {
  const [md, setMd] = useState(null); const [err, setErr] = useState(""); const [q, setQ] = useState("");
  useEffect(() => { getDocumentation().then(setMd).catch((e) => setErr(e.message)); }, []);
  const blocks = useMemo(() => (md ? parse(md) : []), [md]);
  const toc = blocks.filter((b) => b.t === "h" && b.n === 2);
  const match = (b) => !q || (Array.isArray(b.v) ? b.v.join(" ") : String(b.v || "")).toLowerCase().includes(q.toLowerCase());
  if (err) return <div className="alert">{err}</div>;
  if (!md) return <p className="muted">Loading the documentation…</p>;
  // when searching, show only the sections (## headings) that contain the text
  const sections = []; let cur = { head: null, items: [] };
  blocks.forEach((b) => { if (b.t === "h" && b.n <= 2) { if (cur.head || cur.items.length) sections.push(cur); cur = { head: b, items: [] }; } else cur.items.push(b); });
  sections.push(cur);
  const shown = sections.filter((s) => !q || s.items.some(match) || (s.head && match(s.head)));
  return (
    <div className="doc-layout">
      <nav className="doc-toc card" aria-label="Sections">
        <input type="search" placeholder="Search the documentation…" value={q} onChange={(e) => setQ(e.target.value)} />
        <ul>{toc.map((h) => <li key={h.v}><a href={`#${slug(h.v)}`} onClick={(e) => { e.preventDefault(); document.getElementById(slug(h.v))?.scrollIntoView({ behavior: "smooth" }); }}>{h.v.replace(/^\d+\.\s*/, "")}</a></li>)}</ul>
      </nav>
      <article className="doc card">
        {shown.length === 0 && <p className="muted">Nothing matches “{q}”.</p>}
        {shown.map((s, k) => <Fragment key={k}>{s.head && <Block b={s.head} />}{s.items.map((b, j) => <Block key={j} b={b} />)}</Fragment>)}
      </article>
    </div>
  );
}
