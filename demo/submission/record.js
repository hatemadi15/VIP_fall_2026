// Record the SpineBench demo page: a title card, each scan's upload and result with captions, and an end card.
// Usage: node record.js <video dir> ; the app must be serving on :7860, and <video dir> must hold title.json and
// end.json ({"title": ..., "seconds": ..., "lines": [...]}) and scans.json.
const { chromium } = require('playwright');
const fs = require('fs');
const [videoDir] = process.argv.slice(2);
// scans.json: [{"path", "label", "expect", "result", "found", "note"}]: the scan, its name, a text its result must
// show, and the captions over its result
const scans = JSON.parse(fs.readFileSync(videoDir + '/scans.json', 'utf8'));
const W = 1440, H = 900;
const card = (title, lines) => `<html><body style="margin:0;background:#0f172a;color:#e2e8f0;font-family:Helvetica,Arial,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh">
<div style="max-width:1160px;padding:40px"><div style="font-size:42px;font-weight:700;margin-bottom:30px">${title}</div>
${lines.map(l => `<div style="font-size:25px;line-height:1.45;margin:14px 0;color:#cbd5e1">${l}</div>`).join('')}</div></body></html>`;
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function caption(page, text) {
  await page.evaluate(t => {
    let el = document.getElementById('demo-caption');
    if (!el) {
      el = document.createElement('div');
      el.id = 'demo-caption';
      el.style.cssText = 'position:fixed;left:24px;bottom:24px;z-index:99999;max-width:440px;' +
        'background:rgba(15,23,42,0.9);color:#f8fafc;font:600 21px/1.4 Helvetica,Arial,sans-serif;padding:12px 20px;' +
        'border-radius:10px;box-shadow:0 4px 18px rgba(0,0,0,0.25);pointer-events:none';
      document.body.appendChild(el);
    }
    el.textContent = t;
    el.style.display = t ? 'block' : 'none';
  }, text);
}

(async () => {
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: W, height: H }, recordVideo: { dir: videoDir, size: { width: W, height: H } } });
  const page = await context.newPage();
  const title = JSON.parse(fs.readFileSync(videoDir + '/title.json', 'utf8'));
  await page.setContent(card(title.title, title.lines)); await sleep((title.seconds || 14) * 1000);
  await page.goto('http://127.0.0.1:7860', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('input[type=file]', { state: 'attached', timeout: 60000 }); await sleep(1500);
  const inputs = await page.locator('input[type=file]').count();
  await caption(page, 'The SpineBench demo app, open in a browser'); await sleep(3500);
  for (let i = 0; i < scans.length; i++) {
    const scan = scans[i];
    await page.evaluate(() => window.scrollTo(0, 0)); await sleep(600);
    if (i > 0) {  // clear the previous upload so that the upload box takes a new file; the old result stays until then
      await page.locator('button[aria-label="Clear"]').first().click();
      await page.waitForFunction(n => document.querySelectorAll('input[type=file]').length >= n, inputs, { timeout: 30000 });
      await sleep(800);
    }
    await caption(page, `Scan ${i + 1} of ${scans.length}: ${scan.label}. Upload it.`); await sleep(2500);
    await page.locator('input[type=file]').first().setInputFiles(scan.path);
    // wait for this scan's own result: the text it must show (its size), not the previous scan's "Segmented in"
    await page.waitForFunction(e => { const t = document.body.innerText; return (e ? t.includes(e) && t.includes('Segmented in') : t.includes('Segmented in')) || t.includes('cannot be used') || t.includes('failed'); }, scan.expect || '', { timeout: 180000 });
    const shown = await page.evaluate(() => document.body.innerText);
    if (scan.expect && !shown.includes(scan.expect)) throw new Error(`scan ${i + 1}: the page does not show "${scan.expect}"`);
    await sleep(1000);
    await caption(page, scan.result); await sleep(7000);
    await caption(page, scan.found); await sleep(8000);
    await caption(page, scan.note || 'Through the sagittal slices');
    const slider = page.locator('input[type=range]').first();
    await slider.focus();
    for (let k = 0; k < 8; k++) { await page.keyboard.press('ArrowLeft'); await sleep(380); }
    for (let k = 0; k < 16; k++) { await page.keyboard.press('ArrowRight'); await sleep(380); }
    for (let k = 0; k < 8; k++) { await page.keyboard.press('ArrowLeft'); await sleep(380); }
    await sleep(1500);
    await caption(page, 'The segmentation off, then on again');
    const toggle = page.getByLabel('Show the segmentation');
    await toggle.click(); await sleep(2500); await toggle.click(); await sleep(2500);
    await caption(page, 'Measurements per level, then each structure, its size and its slices');
    for (let y = 0; y <= 1500; y += 150) { await page.evaluate(v => window.scrollTo({ top: v, behavior: 'smooth' }), y); await sleep(800); }
    await sleep(4500);
    await caption(page, '');
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'smooth' })); await sleep(1500);
  }
  const end = JSON.parse(fs.readFileSync(videoDir + '/end.json', 'utf8'));
  await page.setContent(card(end.title, end.lines)); await sleep((end.seconds || 14) * 1000);
  await context.close(); await browser.close();
  console.log('recorded', fs.readdirSync(videoDir).filter(f => f.endsWith('.webm')));
})().catch(e => { console.error(e); process.exit(1); });
