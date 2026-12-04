import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import test from 'node:test';
import { landingOrigin, operatorRequest, productionLanding, sessionEndpoint } from '../scripts/operator-request.mjs';

async function listen(t, serve) {
	const server = createServer(serve);
	server.listen(0, '127.0.0.1');
	await once(server, 'listening');
	t.after(() => { server.closeAllConnections(); server.close(); });
	return 'http://127.0.0.1:' + server.address().port;
}

test('the unattended check refuses a foreign landing page before using a credential', () => {
	assert.equal(productionLanding(landingOrigin + '/examples'), landingOrigin + '/examples');
	for (const url of ['http://dewml.dev', 'https://dewml.dev:444', 'https://other.invalid', 'blob:https://dewml.dev/test']) {
		assert.throws(() => productionLanding(url));
	}
	assert.equal(operatorRequest(sessionEndpoint, 'POST', 'https://other.invalid', '{}', 'fixture'), null);
});

test('only the session POST receives the bearer; a redirect is never followed', async (t) => {
	const foreignRequests = [];
	const other = await listen(t, (req, res) => { foreignRequests.push(req.headers.authorization); res.end(); });
	const destination = other + '/v1/sessions';
	// An unmatched browser request is untouched by the privileged client.
	assert.equal(operatorRequest(destination, 'POST', landingOrigin, '{}', 'fixture'), null);
	await fetch(destination, { method: 'POST' });
	assert.deepEqual(foreignRequests, [undefined]);
	const received = [];
	const api = await listen(t, (req, res) => {
		received.push(req.headers.authorization);
		res.writeHead(307, { location: destination }); res.end();
	});
	const request = operatorRequest(sessionEndpoint, 'POST', landingOrigin, '{}', 'fixture');
	// Deliver the real Request to a loopback origin instead of contacting production.
	await assert.rejects(fetch(new Request(api + '/v1/sessions', request)));
	assert.deepEqual(received, ['Bearer fixture']);
	assert.deepEqual(foreignRequests, [undefined]);
});
