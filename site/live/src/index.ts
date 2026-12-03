// live.dewml.dev. The page asks for a session with a Turnstile token, gets a
// short-lived token back, and opens the session's WebSocket with it.
//
//   POST /v1/sessions            {"turnstile": "<token>"} -> {id, token, socket, limits}; the operator's
//                                (Authorization: Bearer OPERATOR_SECRET) passes no visitor challenge: the site's
//                                unattended cell check (scripts/run-cells.mjs --operator-secret-file)
//   GET  /v1/sessions/<id>/ws?token=...   WebSocket to the session's kernel
//   GET  /v1/status              {active, maxSessions, budgetUsedSeconds, budgetSeconds}

import { type Opened, type Refusal, coordinatorOf } from './coordinator';
import { DEADLINE_HEADER, SESSION_HEADER } from './shared-host';
import { limitsOf } from './limits';
import { digestIp, sign, verify } from './token';
import { visitorKey } from './visitor';
import { operatorAuthorized } from './operator';
import { prunable } from './snapshot-ledger';
import { warm } from './warm';

export { Coordinator } from './coordinator';
export { SharedHost } from './shared-host';
export { ModelPool } from './model-pool';
export { SnapshotRegistry } from './snapshots';
export { SnapshotPreparer } from './preparer';

const REFUSALS: Record<Refusal, string> = {
	busy: 'Every live kernel is in use right now. Try again in a minute, or open the notebook in Colab.',
	'too-many-tabs': 'Live cells are open in three of your tabs. Close one of them, or wait for it to stop, and try again.',
	'too-many-starts': 'You have started several live kernels in the last few minutes. Wait a little, or open the notebook in Colab.',
	budget: "Today's time for live kernels is used up. It resets at midnight UTC; Colab runs the notebook now.",
};

function reply(body: unknown, status: number, headers: HeadersInit, extra: HeadersInit = {}): Response {
	return Response.json(body, { status, headers: { ...Object.fromEntries(new Headers(headers)), ...Object.fromEntries(new Headers(extra)) } });
}

/** The origins the page is served from, and the hostnames its Turnstile widget runs on. */
const listed = (value: string): string[] => value.split(/\s+/).filter(Boolean);

async function passesTurnstile(env: Env, token: string, ip: string): Promise<boolean> {
	const form = new FormData();
	form.append('secret', env.TURNSTILE_SECRET);
	form.append('response', token);
	form.append('remoteip', ip);
	const response = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', { method: 'POST', body: form });
	if (!response.ok) return false;
	const outcome = await response.json<{
		success: boolean;
		hostname?: string;
		action?: string;
		metadata?: { result_with_testing_key?: boolean };
	}>();
	if (!outcome.success) return false;
	// Cloudflare's test secret passes every token and names no real hostname or action.
	if (outcome.metadata?.result_with_testing_key) return env.TURNSTILE_TEST_KEYS === 'accept';
	return listed(env.TURNSTILE_HOSTNAMES).includes(outcome.hostname ?? '') && outcome.action === 'live-session';
}

async function createSession(request: Request, env: Env, ctx: ExecutionContext, ip: string, cors: HeadersInit): Promise<Response> {
	const body = await request.json<{ turnstile?: unknown }>().catch(() => ({ turnstile: undefined }));
	// The operator's own requests (the unattended cell check) pass no visitor challenge; every other limit holds.
	if (!operatorAuthorized(request, env)) {
		if (typeof body.turnstile !== 'string' || body.turnstile.length === 0 || body.turnstile.length > 4096) {
			return reply({ error: 'turnstile', message: 'The page did not send a Turnstile token.' }, 400, cors);
		}
		if (!(await passesTurnstile(env, body.turnstile, ip))) {
			return reply({ error: 'turnstile', message: 'The bot check did not pass. Reload the page and try again.' }, 403, cors);
		}
	}
	const now = Date.now();
	// Any Kernel object answers with the image of the deploy it runs in.
	const pool = env.POOL.get(env.POOL.idFromName('global'));
	const image = await pool.image();
	// The registry's generation is not this deploy's pinned commit (none, or the last deploy's, which no one warmed
	// this one from), or the pool does not serve it, or has no warm host (the preview keeps none): this request
	// starts the pinned generation's preparation, leased, or hands the pool the generation and asks it for a host,
	// and the last generation serves meanwhile.
	const active = await env.SNAPSHOTS.get(env.SNAPSHOTS.idFromName('global')).previous();
	if (active?.commit !== env.SNAPSHOT_COMMIT || active.snapshot.id !== image) ctx.waitUntil(warm(env));
	if (!image) {
		return reply({ error: 'warming', message: 'The shared model is warming up. Try again in a minute.' },
			503, cors, { 'Retry-After': '30' });
	}
	const opened: Opened = await coordinatorOf(env).open(await digestIp(env.SESSION_SECRET, visitorKey(ip)), now, image);
	if (!opened.ok) {
		return reply({ error: opened.reason, message: REFUSALS[opened.reason], retryAfter: opened.retryAfter }, 429, cors, {
			'Retry-After': String(opened.retryAfter),
		});
	}
	
	const limits = limitsOf(env);
	// The token outlives the session a little, so a page that connects late still gets in.
	const expires = now + (limits.wallSeconds + 60) * 1000;
	const token = await sign(env.SESSION_SECRET, opened.id, expires);
	const socket = `wss://${new URL(request.url).host}/v1/sessions/${opened.id}/ws?token=${encodeURIComponent(token)}`;
	return reply(
		{ id: opened.id, token, socket, limits: { idleSeconds: limits.idleSeconds, wallSeconds: limits.wallSeconds } },
		201,
		cors,
	);
}

async function connect(request: Request, env: Env, id: string): Promise<Response> {
	const token = new URL(request.url).searchParams.get('token') ?? '';
	if ((await verify(env.SESSION_SECRET, token, Date.now())) !== id) return new Response('bad token', { status: 403 });
	if (!(await coordinatorOf(env).isOpen(id))) return new Response('this session is over', { status: 410 });
	const forwarded = new Request(request.url, request);
	forwarded.headers.set(SESSION_HEADER, id);
	const pool = env.POOL.get(env.POOL.idFromName('global'));
	// A session that already holds a host (a reconnect) keeps it, whatever the pool's free capacity.
	const held = await pool.allocated(id);
	const image = held?.image ?? (await pool.image());
	if (!image) return new Response('queued for a warm model host', { status: 503 });
	const host = held?.host ?? (await pool.allocate(id, image));
	const end = await coordinatorOf(env).started(id, Date.now(), image);
	if (end === null) {
		await pool.close(id);
		return new Response('this session is over', { status: 410 });
	}
	// The session's one end, whichever connection of it this is; set here, over anything the page sent.
	forwarded.headers.set(DEADLINE_HEADER, String(end));
	return env.SHARED.get(env.SHARED.idFromName(host)).fetch(forwarded);
}

export default {
	async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
		const url = new URL(request.url);
		if (url.pathname === '/v1/operator/retire' && request.method === 'POST') {
			if (!operatorAuthorized(request, env)) return new Response('Forbidden', { status: 403 });
			const host = url.searchParams.get('host') ?? '';
			await env.POOL.get(env.POOL.idFromName('global')).retire(host);
			return Response.json({ retired: host });
		}
		if (url.pathname === '/v1/operator/snapshots') {
			if (!operatorAuthorized(request, env)) return new Response('Forbidden', { status: 403 });
			// GET says which recorded snapshots may go; POST forgets them, so nothing restores one
			// again, and live/snapshots.mjs then deletes their tags with the operator's login.
			const preparers = ['trusted', 'trial'].map((name) => env.PREPARER.get(env.PREPARER.idFromName(name)));
			const active = (await env.SNAPSHOTS.get(env.SNAPSHOTS.idFromName('global')).previous())?.snapshot.id;
			const live = new Set([...await env.POOL.get(env.POOL.idFromName('global')).snapshots(), ...(active ? [active] : [])]);
			const plan = prunable((await Promise.all(preparers.map((preparer) => preparer.snapshots()))).flat(), live);
			if (request.method === 'POST') await Promise.all(preparers.map((preparer) => preparer.forget(plan.delete)));
			return Response.json({ ...plan, live: [...live] });
		}
		if (url.pathname === '/v1/operator/preparation' && request.method === 'GET') {
			// Where the pinned generation's preparation stands: the registry's lease, failure and alarm, each
			// preparer's phase and the job it holds.
			if (!operatorAuthorized(request, env)) return new Response('Forbidden', { status: 403 });
			// A preparer an alarm still holds runs the code it started on, which may answer `held` with an error: that
			// error is the operator's to read, beside what the rest answered.
			const read = <T>(ask: () => Promise<T>) => ask().catch((error: unknown) => ({ error: String(error) }));
			const preparers = Object.fromEntries(await Promise.all(['trusted', 'trial'].map(async (name) => {
				const preparer = env.PREPARER.get(env.PREPARER.idFromName(name));
				return [name, { phase: await read(() => preparer.status()), job: await read(() => preparer.held()) }];
			})));
			return Response.json({ registry: await env.SNAPSHOTS.get(env.SNAPSHOTS.idFromName('global')).status(),
				pinned: env.SNAPSHOT_COMMIT, preparers });
		}
		if (url.pathname === '/v1/operator/trial') {
			if (!operatorAuthorized(request, env)) return new Response('Forbidden', { status: 403 });
			const registry = env.SNAPSHOTS.get(env.SNAPSHOTS.idFromName('global'));
			// A trial the preparer refused (it runs one already) is said here, and the one it runs stays reported.
			const refused = request.method === 'POST'
				? await registry.trial(new URL(request.url).searchParams.get('commit') ?? '') : null;
			return Response.json({ ...(await registry.trialled()), ...(refused ? { refused } : {}) });
		}
		if (url.pathname === '/v1/operator/warm' || url.pathname === '/v1/operator/status') {
			if (!operatorAuthorized(request, env)) return new Response('Forbidden', { status: 403 });
			const pool = env.POOL.get(env.POOL.idFromName('global'));
			if (url.pathname.endsWith('/warm') && request.method === 'POST') {
				await warm(env, { retryNow: true });
			} else if (request.method !== 'GET') return new Response('Method not allowed', { status: 405 });
			return Response.json(await pool.status());
		}

		const origin = request.headers.get('Origin');
		const allowed = listed(env.ALLOWED_ORIGINS);
		const cors: HeadersInit = {
			'Access-Control-Allow-Origin': origin && allowed.includes(origin) ? origin : allowed[0],
			'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
			'Access-Control-Allow-Headers': 'Content-Type',
			'Access-Control-Max-Age': '86400',
			Vary: 'Origin',
		};
		if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
		if (!origin || !allowed.includes(origin)) return reply({ error: 'origin', message: 'Live kernels open only from dewml.dev.' }, 403, cors);

		const ip = request.headers.get('CF-Connecting-IP') ?? 'unknown';
		const { success } = await env.REQUESTS.limit({ key: visitorKey(ip) });
		if (!success) return reply({ error: 'rate', message: 'Too many requests. Wait a minute.' }, 429, cors, { 'Retry-After': '60' });

		if (url.pathname === '/v1/sessions' && request.method === 'POST') return createSession(request, env, ctx, ip, cors);
		if (url.pathname === '/v1/status' && request.method === 'GET') return reply(await coordinatorOf(env).status(Date.now()), 200, cors);
		const socket = /^\/v1\/sessions\/([0-9a-f-]{36})\/ws$/.exec(url.pathname);
		if (socket && request.headers.get('Upgrade')?.toLowerCase() === 'websocket') return connect(request, env, socket[1]);
		return reply({ error: 'not-found' }, 404, cors);
	},
} satisfies ExportedHandler<Env>;
