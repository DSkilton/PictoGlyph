import test from 'node:test';
import assert from 'node:assert/strict';
import {createClient,ApiError} from '../collaboration/src/api.js';
import {proposedValue} from '../collaboration/src/fields.js';

test('login sends fresh CSRF and same-origin form credentials without import token',async()=>{
    const calls=[];
    const client=createClient(async(path,options)=>{
        calls.push({path,options});
        return path.endsWith('/csrf')?new Response(JSON.stringify({headerName:'X-CSRF-TOKEN',token:'fixture'}),{status:200}):new Response(null,{status:204});
    });
    await client.login('researcher@example.ac.uk','fixture passphrase');
    assert.equal(calls[0].path,'/api/auth/csrf');
    assert.equal(calls[1].path,'/api/auth/login');
    assert.equal(calls[1].options.credentials,'same-origin');
    assert.equal(calls[1].options.cache,'no-store');
    assert.equal(calls[1].options.headers['X-CSRF-TOKEN'],'fixture');
    assert.equal(calls[1].options.headers['X-PictoGlyph-Import-Token'],undefined);
    assert.equal(calls[1].options.body.get('username'),'researcher@example.ac.uk');
});

test('failed request is not retried or redirected',async()=>{
    const client=createClient(async()=>new Response(null,{status:403}));
    await assert.rejects(client.me(),error=>error instanceof ApiError&&error.status===403);
});

test('date and unknown values retain their types',()=>{
    assert.equal(proposedValue('date_from','-500'),-500);
    assert.equal(proposedValue('material','stone'),'stone');
    assert.equal(proposedValue('material','',true),null);
    assert.throws(()=>proposedValue('date_to','2020.5'));
    assert.throws(()=>proposedValue('not_a_field','x'));
});
