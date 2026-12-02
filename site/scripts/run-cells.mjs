// node scripts/run-cells.mjs URL [out] [--headed]: on a deployed landing page, press Run on every example that runs
// on the live pool, one after another as a visitor would: the hero, each pool cell of snippets/cells.json, text
// generation and the sampler. Each must finish with output it produced, not its recording, and is screenshotted at
// 1440 and 390 wide. It runs on dewml.dev, against production's live pool and Turnstile: the live worker opens
// sessions only for the page's own origin, and there is no hosted preview (retired 2026-12-02) and no test key in
// production. A cell whose bot check did not complete (it could not load, failed, timed out or was refused) has no
// verdict: its program never ran, so it is neither a failure nor a pass. Headless Chrome on a datacenter runner
// (site.yml's cells job) is often challenged; a person's run (`--headed`, a visible Chrome, where the widget asks
// for a click when it needs one) is the production smoke. Exits 1 if the page lacks an example, or any stops with
// an error, shows nothing new, or has not finished within its time; else 3 if any has no verdict; else 0.
import { mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

const headed = process.argv.includes('--headed');
const [url, out = 'cells'] = process.argv.slice(2).filter((argument) => argument !== '--headed');
if (!url) throw new Error('usage: node scripts/run-cells.mjs URL [out] [--headed]');
const LIMIT = 8 * 60_000; // an example may wait its turn on a busy host before it runs
// The page's words for a bot check that did not complete (src/scripts/live.ts, live/src/index.ts' 403).
const CHALLENGE = /The bot check (could not load|failed|timed out|did not pass)/;
const { pool } = JSON.parse(readFileSync(new URL('../snippets/cells.json', import.meta.url), 'utf8'));

// What each kind of example on the page is made of, and when it has finished.
const cell = (name) => ({
	name,
	root: `[data-landing-cell="${name}"]`,
	run: '[data-cell-run]',
	output: '[data-cell-output]',
	finished: (root) => {
		const text = root.querySelector('[data-cell-status]').textContent;
		return /^Ran in /.test(text) ? 'ok' : /stopped|^Stopped|Press Run to start a new one|error|timed out|Try again|bot check/i.test(text) ? text : '';
	},
});
const examples = [
	...['hero', ...pool].map(cell),
	{
		name: 'text',
		root: '[data-live-text]',
		run: '[data-text-run]',
		output: '[data-text-output]',
		finished: (root) => {
			const text = root.querySelector('[data-text-status]').textContent;
			return /^Generated in /.test(text) ? 'ok' : /stopped|^Stopped|Press Run to start a new one|error|timed out|Try again|bot check/i.test(text) ? text : '';
		},
	},
	{
		name: 'sampler',
		root: '[data-live-sampler]',
		run: '[data-run]',
		output: '[data-final]',
		finished: (root) => {
			const stage = root.querySelector('.sampler-stage').dataset.stage;
			const text = root.querySelector('[data-status]').textContent;
			return stage === 'done' ? 'ok' : stage === 'error' || /Press Run to start a new one|timed out|Try again|bot check/.test(text) ? text : '';
		},
	},
];

mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: !headed });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on('pageerror', (error) => errors.push(error.message));
await page.goto(url, { waitUntil: 'load' });
let failed = 0;
let unjudged = 0;
for (const example of examples) {
	const panel = page.locator(example.root);
	if ((await panel.count()) !== 1 || (await panel.locator(example.run).count()) !== 1) {
		failed++;
		console.log(`${example.name}: FAILED: the page has no runnable ${example.root}`);
		continue;
	}
	// Mark what the page showed before Run, so only what the run produced counts as output.
	await panel.evaluate((root, selector) => {
		const output = root.querySelector(selector);
		for (const child of output.children) child.dataset.recorded = '';
		output.dataset.recordedSrc = output.getAttribute('src') ?? '';
	}, example.output);
	const started = Date.now();
	await panel.scrollIntoViewIfNeeded();
	await panel.locator(example.run).click();
	const outcome = await page
		.waitForFunction(example.finished, await panel.elementHandle(), { timeout: LIMIT, polling: 500 })
		.then((handle) => handle.jsonValue())
		.catch(() => `no end after ${LIMIT / 60_000} min`);
	const produced = await panel.evaluate((root, selector) => {
		const output = root.querySelector(selector);
		if (output.tagName === 'IMG') return output.getAttribute('src') !== output.dataset.recordedSrc && output.naturalWidth > 0 ? 'a new image' : '';
		return [...output.children].filter((child) => !('recorded' in child.dataset)).map((child) => child.textContent).join('\n').trim();
	}, example.output);
	const ok = outcome === 'ok' && produced.length > 0;
	const challenged = !ok && CHALLENGE.test(outcome);
	failed += ok || challenged ? 0 : 1;
	unjudged += challenged ? 1 : 0;
	const last = produced.split('\n').at(-1).slice(0, 120);
	const verdict = ok ? 'ok' : challenged ? 'NO VERDICT (bot check not completed)' : 'FAILED';
	console.log(`${example.name}: ${verdict} in ${Math.round((Date.now() - started) / 1000)} s · ${outcome} · ${last || 'no new output'}`);
	for (const width of [1440, 390]) {
		await page.setViewportSize({ width, height: 900 });
		await panel.scrollIntoViewIfNeeded();
		await panel.screenshot({ path: path.join(out, `${example.name}-${width}.png`) });
	}
	await page.setViewportSize({ width: 1440, height: 900 });
}
await browser.close();
if (errors.length) console.log(`page errors: ${errors.join(' | ')}`);
console.log(`${examples.length} examples run; ${failed} failed; ${unjudged} without a verdict, their bot check not completed`);
process.exit(failed || errors.length ? 1 : unjudged ? 3 : 0);
