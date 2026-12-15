// Print an HTML file to an A4 PDF with page numbers. Usage: node pdf.js <in.html> <out.pdf> [<footer text>]
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const [src, dst, footer = 'SpineBench: semester submission, 14 December 2026'] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(src), { waitUntil: 'load' });
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({
    path: dst, format: 'A4', printBackground: true, preferCSSPageSize: true, displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate: '<div style="width:100%;font-family:Inter,sans-serif;font-size:7.5px;color:#6b7280;padding:0 16mm;display:flex;justify-content:space-between"><span>' + footer + '</span><span><span class="pageNumber"></span> of <span class="totalPages"></span></span></div>',
  });
  await browser.close();
  console.log('wrote', dst);
})().catch(e => { console.error(e); process.exit(1); });
