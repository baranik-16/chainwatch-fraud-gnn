/**
 * Phase 13 Automated Screenshot & Animation Frame Capture (Playwright).
 * Spawns FastAPI + Vite preview against real artifacts/ and saves:
 *  - Light & Dark desktop (1440x900) screenshots for EVERY screen & key interactive states
 *  - Mobile (390x844) screenshots
 *  - Mid-transition Dark Mode Wipe capture + frame sequences for two animated GIFs
 */
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const webDir = path.join(repoRoot, 'web');
const outDir = path.join(repoRoot, 'docs', 'screenshots');
const framesDir = path.join(repoRoot, 'tmp', 'gif_frames');
const requireFromWeb = createRequire(path.join(webDir, 'package.json'));
const { chromium } = requireFromWeb('playwright');

const PYTHON = path.join(repoRoot, '.venv', 'Scripts', 'python.exe');
const API_URL = 'http://127.0.0.1:8000';
const WEB_URL = 'http://127.0.0.1:4173';

fs.mkdirSync(outDir, { recursive: true });
fs.mkdirSync(path.join(framesDir, 'wipe'), { recursive: true });
fs.mkdirSync(path.join(framesDir, 'flow'), { recursive: true });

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

async function setTheme(page, targetTheme) {
  const curr = await page.evaluate(() => document.documentElement.dataset.theme);
  if (curr !== targetTheme) {
    await page.click('[data-testid="theme-toggle"]');
    await page.waitForTimeout(760);
  }
}

async function captureDesktopTheme(page, theme) {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(WEB_URL, { waitUntil: 'networkidle' });
  await setTheme(page, theme);
  await page.waitForTimeout(900); // allow DecodeText & MaskReveal to settle cleanly

  // 1. Overview
  await page.screenshot({ path: path.join(outDir, `overview_${theme}.png`) });
  console.log(`[SHOT] overview_${theme}.png`);

  // 2. Time-Step Explorer (threshold explorer)
  await page.click('nav[aria-label="Primary sections"] button:has-text("Explorer")');
  await page.waitForSelector('[data-testid="tx-row-expand"]');
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(outDir, `explorer_${theme}.png`) });
  console.log(`[SHOT] explorer_${theme}.png`);

  // 3. Node Investigator expanded + Stage the Focus subgraph on rich 28-node illicit tx #72004593
  await page.fill('input[aria-label="Search transactions by txId"]', '72004593');
  await page.waitForTimeout(450);
  await page.locator('[data-testid="tx-row-expand"]').first().click();
  await page.waitForSelector('canvas[role="img"]');
  await page.waitForSelector('text=Top Contributing Features');
  await page.waitForTimeout(1100); // let d3-force settle cleanly

  // Bookmark for Watchlist shot too (in light pass)
  if (theme === 'light') {
    const saveBtn = page.locator('button[aria-label^="Add tx"]').first();
    if (await saveBtn.isVisible()) {
      await saveBtn.click();
      await page.waitForTimeout(250);
    }
  }

  await page.click('[data-testid="stage-focus-btn"]');
  await page.waitForSelector('text=Focus Stage');
  await page.waitForTimeout(1000);
  await page.screenshot({ path: path.join(outDir, `investigator_focus_${theme}.png`) });
  console.log(`[SHOT] investigator_focus_${theme}.png`);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(300);
  await page.fill('input[aria-label="Search transactions by txId"]', '');
  await page.waitForTimeout(200);

  // 4. Model Arena (head-to-head comparison)
  await page.click('nav[aria-label="Primary sections"] button:has-text("Model Arena")');
  await page.waitForSelector('text=Head-to-Head:');
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(outDir, `model_arena_${theme}.png`) });
  console.log(`[SHOT] model_arena_${theme}.png`);

  // 5. Drift Lab (plus mid-replay state on dark pass)
  await page.click('nav[aria-label="Primary sections"] button:has-text("Drift Lab")');
  await page.waitForSelector('[data-testid="replay-drift-btn"]');
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(outDir, `drift_lab_${theme}.png`) });
  console.log(`[SHOT] drift_lab_${theme}.png`);

  if (theme === 'dark') {
    await page.click('[data-testid="replay-drift-btn"]');
    await page.waitForTimeout(2600); // mid-way around step 43 shutdown!
    await page.screenshot({ path: path.join(outDir, 'drift_lab_replay_mid.png') });
    console.log('[SHOT] drift_lab_replay_mid.png');
    await page.click('[data-testid="replay-drift-btn"]'); // pause
    await page.waitForTimeout(200);
  }

  // 6. Watchlist (add realistic analyst note if textarea visible)
  await page.click('nav[aria-label="Primary sections"] button:has-text("Watchlist")');
  await page.waitForTimeout(600);
  const noteBox = page.locator('textarea').first();
  if (await noteBox.isVisible()) {
    const val = await noteBox.inputValue();
    if (!val) {
      await noteBox.fill('High-confidence illicit cluster at step 42; 11/11 model consensus with strong f_local_54 + f_local_52 SHAP push.');
      await page.waitForTimeout(200);
    }
  }
  await page.screenshot({ path: path.join(outDir, `watchlist_${theme}.png`) });
  console.log(`[SHOT] watchlist_${theme}.png`);

  // 7. About / Method
  await page.click('nav[aria-label="Primary sections"] button:has-text("Method")');
  await page.waitForSelector('text=Research Prototype');
  await page.waitForTimeout(650);
  await page.screenshot({ path: path.join(outDir, `about_${theme}.png`) });
  console.log(`[SHOT] about_${theme}.png`);

  // 8. Hidden /design showcase route
  await page.goto(`${WEB_URL}/design`, { waitUntil: 'networkidle' });
  await page.waitForSelector('text=Hidden Showcase Route');
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(outDir, `design_${theme}.png`) });
  console.log(`[SHOT] design_${theme}.png`);
}

async function captureGifFrames(page) {
  await page.setViewportSize({ width: 1200, height: 750 });

  // GIF 1: Dark Mode Wipe (capture light -> mid-wipe frames -> dark -> back to light)
  await page.goto(WEB_URL, { waitUntil: 'networkidle' });
  await setTheme(page, 'light');
  await page.waitForTimeout(850);

  const wipeDir = path.join(framesDir, 'wipe');
  await page.screenshot({ path: path.join(wipeDir, 'frame_00.png') });
  await page.screenshot({ path: path.join(wipeDir, 'frame_01.png') });

  // Trigger circular View Transition wipe and burst-capture frames immediately during the 650ms transition
  await page.click('[data-testid="theme-toggle"]');
  for (let i = 2; i <= 9; i++) {
    const fname = path.join(wipeDir, `frame_${String(i).padStart(2, '0')}.png`);
    await page.screenshot({ path: fname });
    if (i === 3) {
      fs.copyFileSync(fname, path.join(outDir, 'dark_mode_wipe_mid.png'));
    }
  }
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(wipeDir, 'frame_10.png') });
  await page.screenshot({ path: path.join(wipeDir, 'frame_11.png') });
  console.log('[SHOT] dark_mode_wipe_mid.png + 12 wipe GIF frames captured.');

  // GIF 2: Node Investigation Flow (Explorer -> expand row -> subgraph -> Stage the Focus -> Exit)
  const flowDir = path.join(framesDir, 'flow');
  await setTheme(page, 'dark');
  await page.click('nav[aria-label="Primary sections"] button:has-text("Explorer")');
  await page.waitForSelector('[data-testid="tx-row-expand"]');
  await page.waitForTimeout(550);
  await page.screenshot({ path: path.join(flowDir, 'frame_00.png') });
  await page.screenshot({ path: path.join(flowDir, 'frame_01.png') });

  // Filter pill handoff
  await page.click('button[role="tab"]:has-text("Labelled illicit")');
  await page.waitForTimeout(100);
  await page.screenshot({ path: path.join(flowDir, 'frame_02.png') });
  await page.waitForTimeout(380);
  await page.screenshot({ path: path.join(flowDir, 'frame_03.png') });

  // Expand first row inline
  await page.locator('[data-testid="tx-row-expand"]').first().click();
  await page.waitForSelector('canvas[role="img"]');
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(flowDir, 'frame_04.png') });
  await page.waitForTimeout(750);
  await page.screenshot({ path: path.join(flowDir, 'frame_05.png') });
  await page.screenshot({ path: path.join(flowDir, 'frame_06.png') });

  // Engage Stage the Focus
  await page.click('[data-testid="stage-focus-btn"]');
  await page.waitForSelector('text=Focus Stage');
  await page.waitForTimeout(850);
  await page.screenshot({ path: path.join(flowDir, 'frame_07.png') });
  await page.screenshot({ path: path.join(flowDir, 'frame_08.png') });
  await page.screenshot({ path: path.join(flowDir, 'frame_09.png') });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(300);
  console.log('[SHOT] 10 node investigation flow GIF frames captured.');
}

async function captureMobile(page) {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(WEB_URL, { waitUntil: 'networkidle' });

  await setTheme(page, 'dark');
  await page.waitForTimeout(850);
  await page.screenshot({ path: path.join(outDir, 'mobile_overview_dark.png') });
  console.log('[SHOT] mobile_overview_dark.png');

  await setTheme(page, 'light');
  await page.click('nav[aria-label="Mobile navigation"] button:has-text("Explore")');
  await page.waitForSelector('[data-testid="tx-row-expand"]');
  await page.waitForTimeout(650);
  await page.screenshot({ path: path.join(outDir, 'mobile_explorer_light.png') });
  console.log('[SHOT] mobile_explorer_light.png');

  await setTheme(page, 'dark');
  await page.click('nav[aria-label="Mobile navigation"] button:has-text("Saved")');
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(outDir, 'mobile_watchlist_dark.png') });
  console.log('[SHOT] mobile_watchlist_dark.png');
}

async function main() {
  const apiProc = spawn(PYTHON, ['-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000'], {
    cwd: repoRoot,
    stdio: 'pipe',
  });
  const webProc = spawn('cmd.exe', ['/c', 'npx', 'vite', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], {
    cwd: webDir,
    stdio: 'pipe',
  });

  let browser;
  try {
    await waitForHttp(`${API_URL}/health`, 30000);
    await waitForHttp(WEB_URL, 30000);

    browser = await chromium.launch({ headless: true });
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    const page = await context.newPage();

    await captureDesktopTheme(page, 'light');
    await captureDesktopTheme(page, 'dark');
    await captureMobile(page);
    await captureGifFrames(page);

    console.log('[SHOT] All desktop, mobile, state, and GIF frames captured cleanly!');
  } finally {
    if (browser) await browser.close();
    killTree(webProc);
    killTree(apiProc);
  }
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error('[SHOT FAILED]', err);
    process.exit(1);
  });
