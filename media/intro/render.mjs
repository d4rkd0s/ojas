// node render.mjs stills 0.5,3,... | node render.mjs video out.mp4 [fps] [dur]
import { createRequire } from 'module';
import { spawn } from 'child_process';
// playwright-core: from $PLAYWRIGHT_NODE_MODULES if set, else resolved normally (npm i playwright-core)
const require = createRequire(process.env.PLAYWRIGHT_NODE_MODULES ? process.env.PLAYWRIGHT_NODE_MODULES.replace(/\/?$/, '/') : import.meta.url);
const { chromium } = require('playwright-core');
const [mode, arg, fpsA, durA] = process.argv.slice(2);
const url = 'file://' + new URL('../index.html', import.meta.url).pathname;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
await page.goto(url);
await page.evaluate(() => document.fonts.ready);
const shot = async (t) => { await page.evaluate((t) => window.render(t), t); await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))); return page.screenshot({ type: 'png' }); };
try {
  if (mode === 'stills') {
    const fs = await import('fs');
    for (const t of arg.split(',').map(Number)) fs.writeFileSync(new URL(`./still-${t.toFixed(2)}.png`, import.meta.url), await shot(t));
  } else {
    const fps = Number(fpsA || 30), dur = Number(durA || 24), n = Math.round(fps * dur);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'png', '-i', '-',
      '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-crf', '17', '-preset', 'slow', arg], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let i = 0; i < n; i++) { const buf = await shot(i / fps); if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r)); if (i % 90 === 0) console.log(`frame ${i}/${n}`); }
    ff.stdin.end(); await new Promise(r => ff.on('close', r));
  }
} finally { await browser.close(); }
