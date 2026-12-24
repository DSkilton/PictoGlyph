import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createDemoClient} from '../collaboration/src/demoClient.js';
import {sampleRecords} from '../collaboration/src/sampleRecords.js';
import {metadata, groupByField, matches, joinPage} from '../collaboration/src/collection.js';

test('every illustrative crop is unique, local and packaged for the gateway', () => {
    const client = createDemoClient();
    const paths = sampleRecords.map(row => client.image(row.id));
    assert.equal(new Set(paths).size,sampleRecords.length);
    for (const path of paths) {
        assert.match(path,/^\/assets\/signs\/[a-z]{2}-\d{2}\.svg$/);
        const svg = readFileSync(new URL('../collaboration/public'+path,import.meta.url),'utf8');
        assert.match(svg,/<path /);
        assert.doesNotMatch(svg,/<script|href=|<foreignObject/i);
    }
});

test('distribution links select the same observations as their counts', () => {
    for (const field of ['script','region','material','site','object_type','language']) {
        const groups = groupByField(sampleRecords,field);
        for (const [name,count] of groups) {
            assert.equal(sampleRecords.filter(row => matches(row,{[field]:name})).length,count);
        }
        const missing = sampleRecords.filter(row => matches(row,{missingField:field}));
        assert.equal(groups.reduce((sum,[,n])=>sum+n,missing.length),sampleRecords.length);
    }
});

test('filters combine free text, evidence, dates, image availability and unknowns', () => {
    const record = sampleRecords[0];
    assert.ok(matches(record,{query:' EG-01 ',images:true,missingField:'material',from:'-1430',site:'Thebes'}));
    assert.ok(!matches(record,{to:'-1491'}));
    assert.ok(!matches(record,{material:'Clay'}));
    assert.ok(matches(record,{query:'#101'}));
    assert.ok(!matches({hasImage:false},{images:true}));
    assert.ok(!matches({},{to:'-400'}));
    assert.equal(metadata({metadataAssertions:[{field:'site',value:'An example',status:'UNKNOWN'}]},'site'),null);
});

test('pagination appends records only from the same release', () => {
    const one = {releaseId:1,observations:[{id:1}],nextAfterId:1};
    const two = {releaseId:1,observations:[{id:2}],nextAfterId:null};
    assert.deepEqual(joinPage(one,two),{...two,observations:[{id:1},{id:2}]});
    assert.throws(() => joinPage(one,{...two,releaseId:2}),/another release/);
    assert.equal(one.observations.length,1);
});
