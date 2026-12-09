"""blog/index.md: the post for AI agents, as Markdown, with every figure's numbers. Free.

The page is rendered (so captions built by scripts are there), every appendix section opened, and the article walked
in order: headings, paragraphs with their links, lists, tables, code blocks, and each figure as its title, its caption
and the data it is drawn from (the JSON literal in its script, as built into blog/index.html). Coordinates that only draw a
structure (DRAWING) are left out; arrays longer than MAX_ITEMS and strings longer than MAX_STR are cut, with a note;
every number in full is in the data repository.
Glossary terms (dotted underlines) are listed after the byline with their definitions.

    PLAYWRIGHT_NODEJS_PATH=$(which node) uv run --with playwright python -I blog/build/agent_md.py
"""

import asyncio
import json
import mimetypes
import re
from pathlib import Path

from playwright.async_api import async_playwright

BLOG = Path(__file__).resolve().parent.parent
ORIGIN = "http://blog.local/"
CHROME = Path.home() / ".cache/ms-playwright/chromium-1234/chrome-linux64/chrome"
MAX_ITEMS, MAX_STR = 300, 400

JS = r"""() => {
  document.querySelectorAll('details').forEach(d => d.open = true);
  const abs = h => { try { return new URL(h, 'https://phylo.bio/research/llm-protein-structure').href; } catch (e) { return h; } };
  const gloss = new Map();
  const inl = n => {
    if (n.nodeType === 3) return n.textContent.replace(/\s+/g, ' ');
    if (n.nodeType !== 1 || /^(SCRIPT|STYLE|SVG|CANVAS|BUTTON)$/.test(n.tagName)) return '';
    const t = [...n.childNodes].map(inl).join('');
    if (n.matches('.gl')) { gloss.set(n.textContent.replace(/\s+/g, ' ').trim(), n.dataset.def); return t; }
    if (n.tagName === 'A') { const h = n.getAttribute('href') || ''; return h.startsWith('#') ? t : `[${t.trim()}](${abs(h)})`; }
    if (/^(B|STRONG)$/.test(n.tagName)) return t.trim() ? `**${t.trim()}**` : t;
    if (/^(I|EM)$/.test(n.tagName)) return t.trim() ? `*${t.trim()}*` : t;
    if (n.tagName === 'CODE') return '`' + t + '`';
    if (n.tagName === 'BR') return '\n';
    return t;
  };
  const out = [];
  const fig = f => {
    const id = f.id || '';
    const head = [...f.querySelectorAll('[class$="-head"], [class*="title"]')].map(e => (e.children.length ? [...e.children].map(c => c.innerText.trim()).filter(Boolean).join(' · ') : e.innerText.trim())).filter(Boolean)[0] || '';
    const cap = f.querySelector('figcaption');
    out.push(`**Figure${head ? ': ' + head : ''}**` + (id ? ` (\`${id}\`)` : ''));
    if (cap && cap.innerText.trim()) out.push(inl(cap).trim());
    f.querySelectorAll('table').forEach(table);
    if (id) out.push(`{{DATA:${id}}}`);
  };
  const table = t => {
    const rows = [...t.querySelectorAll('tr')].map(r => [...r.children].map(c => inl(c).trim().replace(/\|/g, '\\|')));
    if (!rows.length) return;
    const w = Math.max(...rows.map(r => r.length));
    out.push([rows[0], Array(w).fill('---'), ...rows.slice(1)].map(r => '| ' + r.join(' | ') + ' |').join('\n'));
  };
  const walk = el => {
    for (const n of el.children) {
      if (n.matches('nav.toc, script, style, .app-peek, .gl-tip, .format-tip')) continue;
      if (n.tagName === 'FIGURE') { fig(n); continue; }
      const h = /^H([1-4])$/.exec(n.tagName);
      if (h) { out.push('#'.repeat(+h[1]) + ' ' + n.innerText.trim()); continue; }
      if (n.tagName === 'SUMMARY') { out.push('#### ' + n.innerText.trim()); continue; }
      if (n.tagName === 'P') { const t = inl(n).trim(); if (t) out.push(n.matches('.subtitle') ? `*${t}*` : t); continue; }
      if (/^(UL|OL)$/.test(n.tagName)) { out.push([...n.children].map((li, i) => (n.tagName === 'OL' ? `${i + 1}. ` : '- ') + inl(li).trim()).join('\n')); continue; }
      if (n.tagName === 'TABLE') { table(n); continue; }
      if (n.tagName === 'PRE') { out.push('```\n' + n.innerText.replace(/\n$/, '') + '\n```'); continue; }
      if (n.tagName === 'HR') continue;
      if (n.tagName === 'DIV' && !n.children.length && n.innerText.trim()) { out.push(inl(n).trim()); continue; }
      walk(n);
    }
  };
  walk(document.querySelector('main') || document.body);
  return { md: out.join('\n\n'), gloss: [...gloss] };
}"""


# coordinates that only draw a structure (the 3D views and task sketches), not results
DRAWING = {"views", "pdb", "pdb_text", "A", "B", "Btrue", "truthBB", "modelBB"}


def shrink(x):
    if isinstance(x, dict):
        return {k: (f"(coordinates for the drawing, {len(json.dumps(v)):,} characters, omitted)"
                    if k in DRAWING and len(json.dumps(v)) > 3000 else shrink(v)) for k, v in x.items()}
    if isinstance(x, list):
        if len(x) > MAX_ITEMS:
            return [shrink(v) for v in x[:20]] + [f"... {len(x) - 20} more items, in the data repository"]
        return [shrink(v) for v in x]
    if isinstance(x, str) and len(x) > MAX_STR:
        return x[:120] + f"... ({len(x)} characters in all)"
    return x


def figure_data(page: str) -> dict:
    """id -> the first JSON literal in that figure's scripts (after /*DATA*/, const D|DATA|X =)."""
    out = {}
    for m in re.finditer(r'<figure[^>]*\bid="([^"]+)"', page):
        fid, end = m.group(1), page.find("</figure>", m.end())
        body = page[m.end():end]
        for mk in re.finditer(r"/\*DATA\*/\s*(?:const\s+\w+\s*=\s*)?|const\s+(?:D|DATA|X)\s*=\s*", body):
            i = mk.end()
            if i < len(body) and body[i] in "{[":
                try:
                    out[fid] = json.JSONDecoder().raw_decode(body, i)[0]
                    break
                except json.JSONDecodeError:
                    continue
    return out


async def serve(route):
    p = BLOG / route.request.url[len(ORIGIN):].split("?")[0]
    if p.is_file():
        await route.fulfill(body=p.read_bytes(), content_type=mimetypes.guess_type(str(p))[0] or "text/plain")
    else:
        await route.continue_()


async def main() -> None:
    async with async_playwright() as pw:
        b = await pw.chromium.launch(executable_path=str(CHROME))
        pg = await b.new_page(viewport={"width": 1280, "height": 1000})
        await pg.route(ORIGIN + "**", serve)
        await pg.goto(ORIGIN + "index.html")
        await pg.wait_for_timeout(4000)
        r = await pg.evaluate(JS)
        await b.close()
    data = figure_data((BLOG / "index.html").read_text())
    md = r["md"]
    for fid in re.findall(r"\{\{DATA:([^}]+)\}\}", md):
        d = data.get(fid)
        block = "" if d is None else "Data:\n\n```json\n" + json.dumps(shrink(d), separators=(",", ":"), ensure_ascii=False) + "\n```"
        md = md.replace("{{DATA:" + fid + "}}", block, 1)
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    gloss = "\n".join(f"- **{t}**: {d}" for t, d in r["gloss"] if d)
    head = ("<!-- This is the post as Markdown for AI agents: the same text, every figure's caption and the numbers each "
            "figure is drawn from. The page: https://phylo.bio/research/llm-protein-structure -->\n\n")
    out = BLOG / "index.md"
    # the glossary right after the byline: fetch tools often read only the first part of a long page
    by = md.index("\n\n", md.index("December 2026")) if "December 2026" in md else 0
    md = md[:by] + ("\n\n## Glossary\n\n" + gloss if gloss else "") + md[by:]
    out.write_text(head + md + "\n")
    print("wrote", out, f"{out.stat().st_size // 1024} KB,", len(data), "figures with data")


asyncio.run(main())
