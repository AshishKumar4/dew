// node scripts/run-cells.mjs URL [out] [--operator-secret-file PATH]: on a deployed landing page, press Run on every
// example that runs on the live pool, one after another as a visitor would: the hero, each pool cell of
// snippets/cells.json, text generation and the sampler. Each must finish with output it produced, not its
// recording, and is screenshotted at 1440 and 390 wide. Exits 1 if the page lacks one of them, or any stops with an
// error, shows nothing new, or has not finished within its time. It runs on the deployed site, dewml.dev, against
// production's live pool: there is no hosted preview (retired 2026-12-02).
// Two checks, named apart (site.yml): the production smoke, a person's, passes production's Turnstile as a visitor,
// so a challenge that asks for a click stops it; the unattended cell check (--operator-secret-file, the live
// Worker's OPERATOR_SECRET) passes no visitor challenge: its session requests carry the operator's bearer, which
// the Worker takes in a challenge's place, so only the cells decide it. Production's Turnstile is as it was.
import { mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';
import { operatorRequest, productionLanding, sessionEndpoint } from './operator-request.mjs';

const words = process.argv.slice(2);
const at = words.indexOf('--operator-secret-file');
const secretFile = at < 0 ? undefined : words[at + 1];
const [url, out = 'cells'] = words.filter((word, index) => !word.startsWith('--') && (at < 0 || index !== at + 1));
if (!url || (at >= 0 && !secretFile) || words.some((word) => word.startsWith('--') && word !== '--operator-secret-file')) {
	throw new Error('usage: node scripts/run-cells.mjs URL [out] [--operator-secret-file PATH]');
}
const landing = productionLanding(url);
const operatorSecret = secretFile && JSON.parse(readFileSync(path.resolve(secretFile), 'utf8')).OPERATOR_SECRET;
if (secretFile && !operatorSecret) throw new Error('Missing live operator credential.');
const LIMIT = 8 * 60_000; // an example may wait its turn on a busy host before it runs
const { pool } = JSON.parse(readFileSync(new URL('../snippets/cells.json', import.meta.url), 'utf8'));

// What each kind of example on the page is made of, and when it has finished.
const cell = (name) => ({
	name,
	root: `[data-landing-cell="${name}"]`,
	run: '[data-cell-run]',
	output: '[data-cell-output]',
	finished: (root) => {
		const text = root.querySelector('[data-cell-status]').textContent;
		return /^Ran in /.test(text) ? 'ok' : /stopped|^Stopped|Press Run to start a new one|error|timed out|Try again/i.test(text) ? text : '';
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
			return /^Generated in /.test(text) ? 'ok' : /stopped|^Stopped|Press Run to start a new one|error|timed out|Try again/i.test(text) ? text : '';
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
			return stage === 'done' ? 'ok' : stage === 'error' || /Press Run to start a new one|timed out|Try again/.test(text) ? text : '';
		},
	},
];

mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
if (operatorSecret) {
	// The unattended check: the widget's script answers at once with no challenge, and each session request carries
	// the operator's bearer, which the Worker takes in the token's place (live/src/index.ts createSession).
	await page.route('https://challenges.cloudflare.com/turnstile/**', (route) => route.fulfill({
		contentType: 'text/javascript',
		body: 'window.turnstile = { render: (element, options) => { setTimeout(() => options.callback("operator"), 0); '
			+ 'return "operator"; }, remove: () => {} };',
	}));
	await page.route(sessionEndpoint, async (route) => {
		const request = route.request();
		const frame = !request.redirectedFrom() && request.frame() === page.mainFrame() ? request.frame().url() : null;
		const session = operatorRequest(request.url(), request.method(), frame, request.postDataBuffer(), operatorSecret);
		if (!session) return route.continue();
		// Never use route.continue({ headers }): these overrides follow browser redirects.
		const response = await fetch(session).catch(() => null);
		if (!response) return route.abort('failed');
		await route.fulfill({ status: response.status, contentType: 'application/json',
			headers: { 'access-control-allow-origin': new URL(landing).origin }, body: await response.text() });
	});
}
const errors = [];
page.on('pageerror', (error) => errors.push(error.message));
await page.goto(landing, { waitUntil: 'load' });
productionLanding(page.url());
let failed = 0;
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
	failed += ok ? 0 : 1;
	const last = produced.split('\n').at(-1).slice(0, 120);
	console.log(`${example.name}: ${ok ? 'ok' : 'FAILED'} in ${Math.round((Date.now() - started) / 1000)} s · ${outcome} · ${last || 'no new output'}`);
	for (const width of [1440, 390]) {
		await page.setViewportSize({ width, height: 900 });
		await panel.scrollIntoViewIfNeeded();
		await panel.screenshot({ path: path.join(out, `${example.name}-${width}.png`) });
	}
	await page.setViewportSize({ width: 1440, height: 900 });
}
await browser.close();
if (errors.length) console.log(`page errors: ${errors.join(' | ')}`);
console.log(`${examples.length} examples run; ${failed} failed`);
process.exit(failed || errors.length ? 1 : 0);
