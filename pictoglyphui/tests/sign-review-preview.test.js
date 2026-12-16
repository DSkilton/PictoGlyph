import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {buildSignReviewPreview, previewScript, previewPath} from '../signReviewPreview.js';

test('preview reuses the existing sign reviewer without real network or export actions', () => {
    const template = readFileSync(new URL('../../pictoglyphml/experiments/pg_review_workspace.html', import.meta.url), 'utf8');
    const html = buildSignReviewPreview(template);
    assert.equal(previewPath, '/__preview/sign-review');
    assert.match(html, /Preview only/);
    assert.match(html, /previewRequest\('\/api\/review'/);
    assert.match(html, /previewRequest\('\/api\/state'/);
    assert.doesNotMatch(html, /\bfetch\(|href="\/reviews\.json"|Saving to disk|Saved to reviews\.json/);
    assert.match(html, /next\.src=r\.review_image/);
});

test('preview saves practice decisions only in memory and rejects stale versions', async () => {
    const request = runInNewContext(previewScript + '\npreviewRequest', {structuredClone, encodeURIComponent});
    const state = await (await request('/api/state')).json();
    assert.equal(state.rows.length, 2);
    assert.equal(state.reviews.length, 0);
    assert.match(state.rows[0].review_image, /^data:image\/svg\+xml,/);
    const review = {recordId:'preview-1',decision:'SINGLE_SIGN',reviewer:'Test',geometry:{x:1,y:1,width:20,height:20}};
    const save = () => request('/api/review', {method:'POST',body:JSON.stringify({manifestSha256:state.manifestSha256,version:state.version,review})});
    assert.equal((await save()).status, 200);
    assert.equal((await save()).status, 409);
    assert.equal((await (await request('/api/state')).json()).reviews.length, 1);
    assert.equal((await request('/reviews.json')).status, 404);
    const fresh = runInNewContext(previewScript + '\npreviewRequest', {structuredClone, encodeURIComponent});
    assert.equal((await (await fresh('/api/state')).json()).reviews.length, 0);
});
