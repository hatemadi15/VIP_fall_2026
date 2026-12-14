// Screenshot of the app's result for one scan, at device scale 2. Usage: node shot.js <scan> <expect> <out.png>
const { chromium } = require('playwright');
(async () => {
  const [scan, expect, out] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  await page.goto('http://127.0.0.1:7860', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('input[type=file]', { state: 'attached' });
  await page.locator('input[type=file]').first().setInputFiles(scan);
  await page.waitForFunction(e => document.body.innerText.includes(e) && document.body.innerText.includes('Segmented in'), expect, { timeout: 60000 });
  await page.waitForTimeout(2500);
  await page.screenshot({ path: out });
  await browser.close();
  console.log('wrote', out);
})().catch(e => { console.error(e); process.exit(1); });
