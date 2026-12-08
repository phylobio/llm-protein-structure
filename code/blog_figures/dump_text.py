"""Write the rendered page as plain text (what a reader sees, captions included, figures as their text), for AI tools
that cannot read the HTML page. Free.

    PLAYWRIGHT_NODEJS_PATH=$(which node) uv run --with playwright python -I blog/build/dump_text.py OUT.txt
"""

import asyncio
import mimetypes
import sys
from pathlib import Path

from playwright.async_api import async_playwright

BLOG = Path(__file__).resolve().parent.parent
ORIGIN = "http://blog.local/"
CHROME = Path.home() / ".cache/ms-playwright/chromium-1234/chrome-linux64/chrome"

JS = """() => {
  document.querySelectorAll('details').forEach(d => d.open = true);
  document.querySelectorAll('nav.toc, script, style, svg, canvas, button').forEach(e => e.remove());
  document.querySelectorAll('figure').forEach(f => {
    const cap = f.querySelector('figcaption');
    const head = [...f.querySelectorAll('[class$="-head"], [class*="title"]')].map(e => (e.children.length ? [...e.children].map(c => c.innerText.trim()).filter(Boolean).join(' · ') : e.innerText.trim())).filter(Boolean)[0] || '';
    const t = document.createElement('p');
    t.textContent = '[Figure' + (head ? ': ' + head : '') + '] ' + (cap ? cap.innerText.trim() : '');
    f.replaceWith(t);
  });
  return document.body.innerText;
}"""


async def serve(route):
    p = BLOG / route.request.url[len(ORIGIN):].split("?")[0]
    if p.is_file():
        await route.fulfill(body=p.read_bytes(), content_type=mimetypes.guess_type(str(p))[0] or "text/plain")
    else:
        await route.continue_()


async def main(out: str) -> None:
    async with async_playwright() as pw:
        b = await pw.chromium.launch(executable_path=str(CHROME))
        pg = await b.new_page(viewport={"width": 1280, "height": 1000})
        await pg.route(ORIGIN + "**", serve)
        await pg.goto(ORIGIN + "index.html")
        await pg.wait_for_timeout(4000)
        text = await pg.evaluate(JS)
        await b.close()
    lines = [ln.rstrip() for ln in text.splitlines()]
    clean = "\n".join(ln for i, ln in enumerate(lines) if ln or (i and lines[i - 1]))
    Path(out).write_text(clean + "\n")
    print("wrote", out, len(clean), "characters")


asyncio.run(main(sys.argv[1]))
