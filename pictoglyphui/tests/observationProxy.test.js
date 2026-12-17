import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {observationProxy, routeFor} from '../observationProxy.js';
import {cropUrl, matchesFilter, scriptName, statusName} from '../src/api.js';

const profile = 'siglip2-rgb-' + 'a'.repeat(64);

test('allowlisted paths map to the fixed Java API', () => {
    for (const path of ['', '/scripts', '/2', '/2/revisions', '/2/revisions/2/crop', '/2/revisions/2/embeddings', `/2/revisions/2/similar?profileKey=${profile}&limit=10`, '/assets/102173/context', '?afterId=0&limit=50']) assert.equal(routeFor('/api/observations' + path), 'http://127.0.0.1:8080/research/observations' + path);
});

test('reject non-observation endpoints and invalid query parameters', () => {
    assert.equal(routeFor('/api/observations/2/revisions/2/delete'), false);
    assert.equal(routeFor('/api/observations?limit=101'), false);
    assert.equal(routeFor('/api/observations?limit=1&limit=2'), false);
    assert.equal(routeFor('/api/observations/2/revisions/2/similar?profileKey=wrong'), false);
    assert.equal(routeFor('/api/observations/2?token=secret'), false);
    assert.equal(routeFor('/api/observations/2%2frevisions'), false);
    assert.equal(routeFor('/api/observationsX'), null);
});

async function serve(t, fetcher) {
    const handler = observationProxy(fetcher);
    const server = createServer((req, res) => handler(req, res, () => {res.statusCode = 404; res.end();}));
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(() => new Promise(resolve => {server.close(resolve); server.closeAllConnections();}));
    return `http://127.0.0.1:${server.address().port}`;
}

test('no credentials forwarded; crop and JSON responses retain type', async t => {
    let calls = 0;
    const base = await serve(t, async (url, options) => {
        calls++;
        assert.equal(options.headers, undefined);
        assert.equal(options.redirect, 'error');
        return url.endsWith('/crop') ? new Response(new Uint8Array([137,80,78,71]), {headers:{'content-type':'image/png'}}) : Response.json([{id:2,revision:2}]);
    });
    const response = await fetch(base + '/api/observations');
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.deepEqual(await response.json(), [{id:2,revision:2}]);
    assert.equal(response.headers.get('X-PictoGlyph-Import-Token'), null);
    const crop = await fetch(base + cropUrl(2,2));
    assert.equal(crop.headers.get('content-type'), 'image/png');
    assert.deepEqual([...new Uint8Array(await crop.arrayBuffer())], [137,80,78,71]);
    assert.equal(calls,2);
});

test('writes, foreign origins and invalid paths never reach Java', async t => {
    let calls = 0;
    const base = await serve(t, async () => {calls++; return Response.json({});});
    assert.equal((await fetch(base + '/api/observations', {method:'POST'})).status,405);
    assert.equal((await fetch(base + '/api/observations', {headers:{origin:'https://untrusted.example'}})).status,403);
    assert.equal((await fetch(base + '/api/observations/2/revisions/2/approve')).status,404);
    assert.equal(calls,0);
});

test('upstream failures return useful safe errors', async t => {
    const unavailable = await serve(t, async () => {throw Error('sensitive upstream error');});
    const response = await fetch(unavailable + '/api/observations');
    assert.equal(response.status,502);
    assert.equal((await response.text()).includes('sensitive'), false);
    const denied = await serve(t, async () => new Response('secret upstream body',{status:401}));
    const rejected = await fetch(denied + '/api/observations');
    assert.equal(rejected.status,401);
    assert.equal((await rejected.text()).includes('secret'),false);
});

test('script names and loaded-list filters retain missing values', () => {
    assert.equal(scriptName([{id:11,name:'Devanagari'}],11),'Devanagari');
    assert.equal(scriptName([],null),'Unassigned script');
    assert.equal(statusName('CONFIRMED_SINGLE_SIGN'),'confirmed single sign');
    assert.equal(matchesFilter({id:13,scriptId:11},'11','#13'),true);
    assert.equal(matchesFilter({id:13,scriptId:11},'2',''),false);
});


test('explicit local API port is bounded and never changes the upstream host', () => {
    assert.equal(routeFor('/api/observations/scripts', 18080), 'http://127.0.0.1:18080/research/observations/scripts');
    for (const port of [0, 65536, 12.5, 'https://example.com', NaN]) assert.throws(() => observationProxy(fetch, port), /Invalid local Java API port/);
});
