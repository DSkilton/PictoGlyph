const base = '/api/observations';
const defaultPort = 8080;

function upstreamFor(port) {
    if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid local Java API port');
    return `http://127.0.0.1:${port}/research/observations`;
}
const pathPattern = /^\/(?:scripts|assets\/[1-9]\d*\/context|[1-9]\d*(?:\/revisions(?:\/[1-9]\d*\/(?:crop|embeddings|similar))?)?)$/;

export function routeFor(rawUrl, port = defaultPort) {
    const upstream = upstreamFor(port);
    const url = new URL(rawUrl, 'http://localhost');
    if (url.pathname !== base && !url.pathname.startsWith(base + '/')) return null;
    const path = url.pathname.slice(base.length);
    if (path && !pathPattern.test(path)) return false;
    const allowed = !path ? ['afterId', 'limit'] : path.endsWith('/similar') ? ['profileKey', 'limit'] : [];
    for (const key of url.searchParams.keys()) if (!allowed.includes(key) || url.searchParams.getAll(key).length !== 1) return false;
    if (url.searchParams.has('afterId') && !/^\d+$/.test(url.searchParams.get('afterId'))) return false;
    if (url.searchParams.has('limit') && !/^(?:[1-9]|[1-9]\d|100)$/.test(url.searchParams.get('limit'))) return false;
    if (path.endsWith('/similar') && !/^siglip2-rgb-[a-f0-9]{64}$/.test(url.searchParams.get('profileKey') || '')) return false;
    return upstream + path + url.search;
}

export function observationProxy(fetcher = fetch, port = defaultPort) {
    upstreamFor(port);
    return async (req, res, next) => {
        let destination;
        try { destination = routeFor(req.url, port); } catch { destination = false; }
        if (destination === null) return next();
        res.setHeader('Cache-Control', 'no-store');
        res.setHeader('X-Content-Type-Options', 'nosniff');
        const fail = (status, error) => { res.statusCode = status; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify({error})); };
        if (!destination) return fail(404, 'Unknown observation route');
        if (req.method !== 'GET') return fail(405, 'Read-only observation browser');
        const host = req.headers.host || '';
        if (!/^(?:localhost|127\.0\.0\.1)(?::\d+)?$/.test(host) || (req.headers.origin && req.headers.origin !== `http://${host}`) || ['cross-site', 'same-site'].includes(req.headers['sec-fetch-site'])) return fail(403, 'Local same-origin requests only');
        try {
            const result = await fetcher(destination, {redirect: 'error', signal: AbortSignal.timeout(15000)});
            if (result.status === 401) return fail(401, 'Start the Java backend with the local-browser Spring profile enabled. No frontend credential is needed.');
            if (!result.ok) return fail(result.status, `Java observation API returned HTTP ${result.status}`);
            const expected = new URL(destination).pathname.endsWith('/crop') ? 'image/png' : 'application/json';
            const actual = (result.headers.get('content-type') || '').split(';')[0].trim();
            if (actual !== expected) return fail(502, 'Unexpected Java response type');
            res.setHeader('Content-Type', expected);
            res.end(Buffer.from(await result.arrayBuffer()));
        } catch { return fail(502, `Cannot reach Java observation API on port ${port}`); }
    };
}
