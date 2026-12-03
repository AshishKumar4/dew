// The operator bearer belongs to the Node client, never to browser request headers.
export const landingOrigin = 'https://dewml.dev';
export const sessionEndpoint = 'https://live.dewml.dev/v1/sessions';

export function productionLanding(url) {
	const target = new URL(url);
	if (target.protocol !== 'https:' || target.origin !== landingOrigin || target.username || target.password) {
		throw new Error('The live cell check requires the HTTPS production landing origin.');
	}
	return target.href;
}

export function operatorRequest(url, method, frame, body, secret) {
	if (url !== sessionEndpoint || method !== 'POST' || frame === null) return null;
	const source = new URL(frame);
	if (source.protocol !== 'https:' || source.origin !== landingOrigin) return null;
	return new Request(sessionEndpoint, {
		method, body, redirect: 'error',
		headers: { authorization: 'Bearer ' + secret, 'content-type': 'application/json', origin: landingOrigin },
	});
}
