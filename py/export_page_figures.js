// Save every figure and table of the sea-salt page as PNG (2x, light).  [2026-12-16]
// Needs playwright + chromium: run from a folder that has them,
//   PLAYWRIGHT_BROWSERS_PATH=$PWD/b node <repo>/py/export_page_figures.js <repo>/figure/seasalt_constraint
//   optional: page file and prefix, e.g. ... <dir> lifetime.html LT   [2026-12-17]
// Writes PG_Fig01_<slug>.png, PG_Tab01_<slug>.png, PG_FigH1_<slug>.png next to the analysis figures.
const {chromium} = require(require.resolve('playwright', {paths: [process.cwd()]}));
const fs = require('fs'), path = require('path');
(async () => {
  const page = process.argv[3] || 'index.html', pre = process.argv[4] || 'PG';
  const out = path.resolve(process.argv[2]), b = await chromium.launch();
  const p = await b.newPage({viewport: {width: 1200, height: 900}, deviceScaleFactor: 2, colorScheme: 'light'});
  await p.goto('file://' + path.join(out, 'page', page));
  await p.waitForTimeout(1200);
  for (const f of fs.readdirSync(out)) if (new RegExp(`^${pre}_(Fig|Tab)\\w+\\.png$`).test(f)) fs.unlinkSync(path.join(out, f));  // own files of an earlier export
  let n = 0;
  for (const c of await p.$$('figcaption, caption')) {
    const s = (await c.innerText()).trim(), m = s.match(/^(Figure|Table) ([A-Z]?)(\d+)\.\s*(.*)/s);
    if (!m) { console.log('skipped:', s); continue; }
    const id = (m[1] === 'Figure' ? 'Fig' : 'Tab') + (m[2] ? m[2] + m[3] : m[3].padStart(2, '0'));
    const slug = m[4].normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, '_').split('_').filter(Boolean).slice(0, 7).join('_');
    const e = (await c.evaluateHandle(x => x.closest('figure') || x.closest('table'))).asElement();
    await e.screenshot({path: path.join(out, `${pre}_${id}_${slug}.png`)}); n++;
  }
  console.log(n, 'files'); await b.close();
})();
