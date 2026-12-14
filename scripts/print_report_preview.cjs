// Print the self-contained report HTML with local Chromium; do not fetch web assets.
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');

async function main() {
  const [html, pdf, playwrightPath, executablePath] = process.argv.slice(2);
  if (!html || !pdf || !playwrightPath || !executablePath) {
    throw new Error('Usage: node print_report_preview.cjs HTML PDF PLAYWRIGHT_MODULE CHROMIUM_EXECUTABLE');
  }
  const { chromium } = require(path.resolve(playwrightPath));
  const browser = await chromium.launch({ executablePath, headless: true });
  try {
    const page = await browser.newPage();
    await page.route(/^https?:\/\//, route => route.abort());
    await page.goto(pathToFileURL(path.resolve(html)).href, { waitUntil: 'load' });
    await page.evaluate(() => document.fonts.ready);
    await page.emulateMedia({ media: 'print' });
    const diagnostics = await page.evaluate(() => ({
      title: document.title,
      expectedChecked: Number(document.querySelector('main').dataset.checked),
      expectedUnchecked: Number(document.querySelector('main').dataset.unchecked),
      tables: document.querySelectorAll('table').length,
      captions: document.querySelectorAll('.table-block').length,
      links: document.querySelectorAll('a[href]').length,
      checked: [...document.querySelectorAll('li')].filter(x => x.textContent.startsWith('[x]')).length,
      unchecked: [...document.querySelectorAll('li')].filter(x => x.textContent.startsWith('[ ]')).length,
    }));
    if (diagnostics.tables !== 10 || diagnostics.captions !== 8 || diagnostics.checked !== diagnostics.expectedChecked ||
        diagnostics.unchecked !== diagnostics.expectedUnchecked) {
      throw new Error('Unexpected manuscript structure: ' + JSON.stringify(diagnostics));
    }
    await page.pdf({
      path: pdf, format: 'A4', preferCSSPageSize: true, printBackground: true,
      displayHeaderFooter: true,
      headerTemplate: '<div style="width:100%;font:8px Arial;color:#52677d;padding:0 16mm;text-align:right">COMP7608A · TEAM 32 · REVIEW PREVIEW</div>',
      footerTemplate: '<div style="width:100%;font:8px Arial;color:#52677d;padding:0 16mm;display:flex;justify-content:space-between"><span>Review preview · not a submission copy</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'
    });
    fs.writeFileSync(pdf + '.render.json', JSON.stringify(diagnostics, null, 2) + '\n');
    console.log(JSON.stringify(diagnostics));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
