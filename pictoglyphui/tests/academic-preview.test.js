import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createAcademicPreviewClient} from '../src/academicPreview.js';

test('academic preview exposes fictional read-only pages without a backend', async () => {
    const client = createAcademicPreviewClient();
    const session = await client.me();
    assert.ok(session.roles.includes('ROLE_REVIEWER'));
    assert.equal(session.profile.email, 'preview@example.invalid');
    const page = await client.catalogue();
    assert.equal(page.observations[0].releaseKey, 'preview-only');
    assert.equal(page.observations[0].hasImage, false);
    assert.equal(client.image(1), null);
    assert.equal((await client.catalogue({script:'other'})).observations.length, 0);
    assert.equal((await client.pending()).contributions[0].state, 'SUBMITTED');
    assert.equal((await client.mine()).contributions[0].state, 'DRAFT');
    assert.equal((await client.observation(1)).id, 1);
    await assert.rejects(client.observation(99));
    for (const method of ['login','register','verify','resend','requestReset','reset','profile','create','revise','submit','withdraw','review']) {
        await assert.rejects(client[method]({}), /Read-only development preview/);
    }
    assert.equal((await client.pending()).contributions[0].state, 'SUBMITTED');
});

test('preview is explicit local development only and absent from the academic entry', () => {
    const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');
    assert.match(read('../src/LocalApp.jsx'), /import\.meta\.env\.DEV && import\.meta\.env\.MODE === 'academic-preview'/);
    assert.doesNotMatch(read('../collaboration/src/main.jsx'), /academicPreview|LocalApp/);
    assert.doesNotMatch(read('../collaboration/src/App.jsx'), /createAcademicPreviewClient|academicPreview\.js/);
    assert.doesNotMatch(read('../Dockerfile.collaboration'), /COPY src\/academicPreview|COPY src\/LocalApp/);
});
