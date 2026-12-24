import test from 'node:test';
import assert from 'node:assert/strict';
import {createDemoClient} from '../collaboration/src/demoClient.js';

test('interactive demo is isolated, fictional and resets on exit', async()=>{
    const client=createDemoClient();
    const session=await client.me();
    assert.equal(session.profile.email,'demo@example.invalid');
    assert.equal((await client.catalogue()).observations.length,24);
    assert.equal((await client.catalogue({script:'linear-b'})).observations.length,5);
    assert.equal((await client.catalogue({missingField:'material'})).observations.length,4);
    const row=await client.create({observationId:1,field:'material',draft:{proposedValue:'stone',confidence:'LOW',rationale:'Sample',citations:[{citation:'Fictional'}]}});
    assert.equal((await client.submit(row.id,0)).state,'SUBMITTED');
    await assert.rejects(client.submit(row.id,0));
    assert.ok(!(await client.pending()).contributions.some(r=>r.id===row.id));
    const review=(await client.pending()).contributions[0];
    assert.equal((await client.review(review.id,{expectedVersion:0,decision:'ACCEPTED',reason:'Sample'})).state,'ACCEPTED');
    assert.equal((await client.pending()).contributions.length,0);
    await client.profile({displayName:'Changed',orcid:null,biography:'Test',specialismIds:[1]});
    assert.equal((await client.me()).profile.displayName,'Changed');
    assert.equal((await client.selected()).length,1);
    const fresh=createDemoClient();
    assert.equal((await fresh.mine()).contributions.length,1);
    assert.equal((await fresh.pending()).contributions.length,1);
    assert.equal((await fresh.me()).profile.displayName,'Demo researcher');
    await assert.rejects(client.register({}));
});
