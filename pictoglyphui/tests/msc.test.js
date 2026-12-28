import test from 'node:test';
import assert from 'node:assert/strict';
import {archiveIndex, matchesFinding, validateFindings} from '../collaboration/src/findingsModel.js';
import {describeInk, rankShapes, validatePrediction} from '../collaboration/src/imageMatcher.js';
import {examplePack} from './findingsFixture.js';
import {createClient} from '../collaboration/src/api.js';

test('archive supports phase ranges, source searches and negative results without changing legacy findings',()=>{
    const pack = examplePack();
    const finding = {id:'example',phase:'P2–P4',category:'Vision',title:'Example',summary:'Unexpected',status:'negative',
        method:'Control',limitation:'Small sample',source:'Audit',metrics:[{label:'Recall',value:'0.2'}]};
    pack.archive=[finding];
    const index=archiveIndex(validateFindings(pack));
    assert.equal(index.length,9);
    assert.equal(index.filter(row=>matchesFinding(row,'p3'))[0].status,'negative');
    assert.equal(index.filter(row=>matchesFinding(row,'P75')).length,1);
    assert.equal(matchesFinding(finding,'audit'),true);
    pack.archive[0].metrics[0].value={};
    assert.throws(()=>validateFindings(pack));
});

test('the comparison rejects blank images and handles a shifted or reversed-contrast mark',()=>{
    const pixels = new Uint8Array(96*96).fill(255);
    assert.throws(()=>describeInk(pixels),/contrast/);
    for(let y=20;y<63;y++)for(let x=15;x<21;x++)pixels[y*96+x]=0;
    for(let y=58;y<63;y++)for(let x=21;x<55;x++)pixels[y*96+x]=0;
    const vector=describeInk(pixels);
    const shifted = new Uint8Array(pixels.length);
    shifted.set(pixels.slice(0,-12).map(v=>255-v),12);
    assert.equal(rankShapes(describeInk(shifted),[{record:'test',vector}])[0].record,'test');
    assert.deepEqual(rankShapes(vector,[{record:'other',vector:new Float32Array(vector.length)}]),[]);
});

test('an incompatible or unsorted server result is rejected',()=>{
    const model={model:'GlyphCNN',script:'Hiragana',version:'one'};
    const valid={...model,candidates:[{label:'a',score:0.6},{label:'b',score:0.3},{label:'c',score:0.1}]};
    assert.equal(validatePrediction(model,valid).length,3);
    assert.throws(()=>validatePrediction(model,{...valid,version:'two'}));
    valid.candidates.reverse();
    assert.throws(()=>validatePrediction(model,valid));
});

test('prediction accepts only a bounded JPEG and obtains fresh CSRF protection',async()=>{
    const calls=[];
    const api=createClient(async (url,options)=>{
        calls.push({url,options});
        return new Response(JSON.stringify({headerName:'X-CSRF-TOKEN',token:'test'}),{status:200});
    });
    await assert.rejects(api.recognise(new Blob([])));
    await assert.rejects(api.recognise(new Blob([new Uint8Array(220*1024+1)],{type:'image/jpeg'})));
    assert.equal(calls.length,0);
    const image=new Blob(['fixture'],{type:'image/jpeg'});
    await api.recognise(image);
    assert.deepEqual(calls.map(c=>c.url),['/api/auth/csrf','/api/catalogue/recognise']);
    assert.equal(calls[1].options.body,image);
    assert.equal(calls[1].options.headers['X-CSRF-TOKEN'],'test');
});
