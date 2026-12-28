import test from 'node:test';
import {availableModel} from '../collaboration/src/photoSession.js';
import assert from 'node:assert/strict';
import {checkedResults, openPack, runComparison} from '../collaboration/src/photoValidation.js';

const model={ready:true,version:'0d599ab7d6611121',model:'GlyphCNN',script:'Hiragana',classes:4};
const sample={key:'dea34c1fc9e3d604',label:'あ',image:'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='};
const pack={format:'pictoglyph-validation-v1',version:model.version,samples:[sample]};
function result(...names) {
    return {rank:3,candidates:names.map((label,i)=>({label,score:[0.7,0.2,0.1][i],privatePath:'sensitive'}))};
}

function saved() {
    const fit=result('あ','い','う'),centre=result('う','え','い');
    return {version:model.version,classes:4,source:'hiragana-v1-approved',partition:'validation',attempted:500,
        items:[{...sample,fit,centre},{key:'0000000000000002',label:'',fit,centre},{key:'0000000000000003',label:'あ',fit:{error:'sensitive'},centre}]};
}

test('paired metrics are recomputed from ranks, with unlabelled and failed cases visible',()=>{
    const data=checkedResults(saved());
    assert.equal(data.attempted,3);
    assert.equal(data.paired,1);
    assert.equal(data.changedFirstChoice,1);
    assert.equal(data.fitOnlyTopThree,1);
    assert.equal(data.centreOnlyTopThree,0);
    assert.deepEqual(data.fit,{first:1,topThree:1,unlabelled:1,errors:1});
    assert.deepEqual(data.centre,{first:0,topThree:0,unlabelled:1,errors:0});
    assert.doesNotMatch(JSON.stringify(data),/sensitive|iVBORw0KGgo/);
    assert.deepEqual(checkedResults(data),data);
});

test('saved comparison rejects duplicates, unrelated partitions and invalid rankings',()=>{
    assert.throws(()=>checkedResults({...saved(),partition:'test'}));
    const duplicate=saved();
    duplicate.items.push(duplicate.items[0]);
    assert.throws(()=>checkedResults(duplicate));
    const bad=saved();
    bad.items[0].fit.candidates[1].score=0.9;
    assert.throws(()=>checkedResults(bad));
    bad.items[0].fit=result('あ','あ','い');
    assert.throws(()=>checkedResults(bad));
});

test('invalid image packs are rejected before decoding or inference',async()=>{
    await assert.rejects(openPack(pack,{...model,version:'other'}),/matching/);
    await assert.rejects(openPack({...pack,samples:[sample,sample]},model),/distinct/);
    await assert.rejects(openPack({...pack,samples:[{...sample,image:'data:text/html,invalid'}]},model),/PNG/);
    const huge=Buffer.from(sample.image,'base64');
    huge.writeUInt32BE(641,16);
    await assert.rejects(openPack({...pack,samples:[{...sample,image:huge.toString('base64')}]},model),/640/);
});

test('a model change before a run stops all crops',async()=>{
    let sent=0;
    const service={recogniser:async()=>({...model,version:'other'}),recognise:async()=>{sent++;}};
    await assert.rejects(runComparison(pack,model,service,new AbortController().signal,()=>{}),/changed/);
    assert.equal(sent,0);
});

test('comparison sends only JPEGs, paces both methods, and cancels on a service limit',async t=>{
    const context={fillRect(){},save(){},translate(){},rotate(){},drawImage(){},restore(){}};
    const payload=new Blob(['fixture'],{type:'image/jpeg'});
    const image={width:1,height:1,close(){}};
    globalThis.createImageBitmap=async()=>image;
    globalThis.document={createElement:()=>({getContext:()=>context,toBlob:cb=>cb(payload)})};
    t.after(()=>{delete globalThis.document;delete globalThis.createImageBitmap;});
    const delay=t.mock.method(globalThis,'setTimeout',(callback,ms)=>{queueMicrotask(callback);return ms;});
    const prepared=await openPack(pack,availableModel(model));
    const calls=[],progress=[];
    const service={recogniser:async()=>model,recognise:async(...args)=>{
        calls.push(args);
        return {...model,...result('あ','い','う')};
    }};
    const {signal}=new AbortController();
    const data=await runComparison(prepared,availableModel(model),service,signal,n=>progress.push(n));
    assert.equal(delay.mock.callCount(),1);
    assert.ok(delay.mock.calls[0].arguments[1]>=2000);
    assert.deepEqual(progress,[1,2]);
    assert.deepEqual(calls,[[payload,signal],[payload,signal]]);
    assert.equal(data.renderer,'browser');
    assert.equal(data.fit.first,1);
    let sent=0;
    service.recognise=async()=>{sent++;throw Object.assign(new Error('Limit'),{status:429});};
    await assert.rejects(runComparison(prepared,model,service,signal,()=>{}),/Limit/);
    assert.equal(sent,1);
    service.recognise=async()=>{throw Object.assign(new Error('Contrast'),{status:422});};
    const failed=await runComparison(prepared,model,service,signal,()=>{});
    assert.equal(failed.fit.errors,1);
    assert.equal(failed.centre.errors,1);
    const active=new AbortController();
    await assert.rejects(runComparison(prepared,model,service,active.signal,()=>active.abort()),{name:'AbortError'});
});
