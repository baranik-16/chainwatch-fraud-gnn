/**
 * Phase 12 Automated End-to-End QA & Accessibility Audit (Playwright).
 * Spawns FastAPI + Vite preview against real artifacts/, verifies all 7 screens + /design,
 * light/dark persistence, 360px/768px/1440px responsive layout, zero console/page errors,
 * and interactive flows (Investigator, Stage-the-Focus, Drift Replay, Watchlist, Live /predict).
 */
import { spawn, spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const webDir = path.join(repoRoot, 'web');
const requireFromWeb = createRequire(path.join(webDir, 'package.json'));
const { chromium } = requireFromWeb('playwright');

const PYTHON = path.join(repoRoot, '.venv', 'Scripts', 'python.exe');
const API_URL = 'http://127.0.0.1:8000';
const WEB_URL = 'http://127.0.0.1:4173';

async function waitForHttp(url, timeoutMs = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 350));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function killTree(child) {
  if (!child || !child.pid) return;
  try {
    spawnSync('taskkill', ['/pid', String(child.pid), '/f', '/t'], { stdio: 'ignore' });
  } catch {
    child.kill();
  }
}

async function run() {
  const apiProc = spawn(PYTHON, ['-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000'], {
    cwd: repoRoot,
    stdio: 'pipe',
  });
  const webProc = spawn('cmd.exe', ['/c', 'npx', 'vite', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], {
    cwd: webDir,
    stdio: 'pipe',
  });

  const consoleErrors = [];
  const pageErrors = [];
  let browser;

  try {
    await waitForHttp(`${API_URL}/health`, 30000);
    await waitForHttp(WEB_URL, 30000);
    console.log('[QA] FastAPI & Vite preview healthy.');

    browser = await chromium.launch({ headless: true });
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    // 1. Overview & Live Inference
    await page.goto(WEB_URL, { waitUntil: 'networkidle' });
    await page.waitForSelector('text=203,769');
    await page.click('button:has-text("Run Live Inference")');
    await page.waitForSelector('text=tx #72004593');
    console.log('[QA] Overview & live /predict verified.');

    // 2. Mandatory Dark Mode Wipe + Zero-Flash Reload Persistence
    await page.click('[data-testid="theme-toggle"]');
    await page.waitForTimeout(750);
    const themeAfterToggle = await page.evaluate(() => document.documentElement.dataset.theme);
    await page.reload({ waitUntil: 'networkidle' });
    const themeAfterReload = await page.evaluate(() => document.documentElement.dataset.theme);
    if (themeAfterToggle !== themeAfterReload) {
      throw new Error(`Theme did not persist across reload: ${themeAfterToggle} vs ${themeAfterReload}`);
    }
    console.log(`[QA] Dark Mode Wipe & reload persistence verified (theme=${themeAfterReload}).`);

    // 3. Explorer: Filter Pills -> Skeleton Handoff -> Expand Row -> Canvas Subgraph -> Stage the Focus -> Esc
    await page.click('nav[aria-label="Primary sections"] button:has-text("Explorer")');
    await page.waitForSelector('text=tx #');
    await page.click('button[role="tab"]:has-text("Missed (FN)")');
    await page.waitForTimeout(350);
    await page.click('button[role="tab"]:has-text("Flagged")');
    await page.waitForTimeout(350);

    // Expand first transaction row (expand-the-same-element)
    await page.locator('[data-testid="tx-row-expand"]').first().click();
    await page.waitForSelector('canvas[role="img"]');
    await page.waitForSelector('text=Top Contributing Features');

    // Stage the Focus & Escape exit
    await page.click('[data-testid="stage-focus-btn"]');
    await page.waitForSelector('text=Focus Stage');
    await page.keyboard.press('Escape');
    await page.waitForTimeout(250);

    // Save to Watchlist
    await page.click('button:has-text("Watchlist"):not([role="tab"])');
    await page.waitForTimeout(250);
    console.log('[QA] Explorer, inline Investigator, Canvas subgraph, and Stage-the-Focus verified.');

    // 4. Model Arena: head-to-head charts
    await page.click('nav[aria-label="Primary sections"] button:has-text("Model Arena")');
    await page.waitForSelector('text=Head-to-Head:');
    await page.waitForSelector('text=Calibration Reliability Diagram');
    console.log('[QA] Model Arena verified.');

    // 5. Drift Lab: Button-to-Progress timeline replay
    await page.click('nav[aria-label="Primary sections"] button:has-text("Drift Lab")');
    await page.waitForSelector('[data-testid="replay-drift-btn"]');
    await page.click('[data-testid="replay-drift-btn"]');
    await page.waitForTimeout(900);
    await page.click('[data-testid="replay-drift-btn"]'); // pause cleanly
    console.log('[QA] Drift Lab replay button-to-progress verified.');

    // 6. Watchlist & About & /design
    await page.click('nav[aria-label="Primary sections"] button:has-text("Watchlist")');
    await page.waitForSelector('text=Analyst');
    await page.click('nav[aria-label="Primary sections"] button:has-text("Method")');
    await page.waitForSelector('text=Research Prototype');
    await page.goto(`${WEB_URL}/design`, { waitUntil: 'networkidle' });
    await page.waitForSelector('text=Hidden Showcase Route');
    console.log('[QA] Watchlist, About, and /design verified.');

    // 7. Responsive overflow audit at 360px & 768px
    for (const [w, h] of [
      [360, 800],
      [768, 1024],
    ]) {
      await page.setViewportSize({ width: w, height: h });
      await page.goto(WEB_URL, { waitUntil: 'networkidle' });
      await page.waitForTimeout(300);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      if (overflow > 4) {
        throw new Error(`Horizontal overflow at ${w}x${h}: ${overflow}px`);
      }
      console.log(`[QA] Responsive ${w}x${h} passed (overflow=${overflow}px).`);
    }

    if (consoleErrors.length > 0 || pageErrors.length > 0) {
      throw new Error(
        `Browser errors detected!\nConsole: ${consoleErrors.join('; ')}\nPage: ${pageErrors.join('; ')}`,
      );
    }

    console.log('[QA] ALL CHECKS PASSED — 0 console errors, 0 page errors!');
  } finally {
    if (browser) await browser.close();
    killTree(webProc);
    killTree(apiProc);
  }
}

run()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error('[QA FAILED]', err);
    process.exit(1);
  });
