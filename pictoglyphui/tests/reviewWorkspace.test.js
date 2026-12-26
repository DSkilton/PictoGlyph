import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import {createHash} from 'node:crypto';
import {ReviewStore,reviewWorkspace} from '../reviewWorkspace.js';
const sha=b=>createHash('sha256').update(b).digest('hex');
function fixture(t){
    const dir=fs.mkdtempSync(path.join(os.tmpdir(),'pg-review-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
    fs.mkdirSync(path.join(dir,'images'));
    const bytes=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jX1sAAAAASUVORK5CYII=','base64');
    fs.writeFileSync(path.join(dir,'images/preview.png'),bytes);fs.writeFileSync(path.join(dir,'images/original.png'),bytes);
    const manifest={status:'REVIEW_QUEUE_NOT_TRAINING',records:[{record_id:'a',collection:'example',width:1,height:1,review_image:'images/preview.png',original_image:'images/original.png',review_image_sha256:sha(bytes),image_sha256:sha(bytes)}]};
    fs.writeFileSync(path.join(dir,'manifest.json'),JSON.stringify(manifest));
    const item={recordId:'a',decision:'SINGLE_SIGN',reviewer:'DS',evidence:'One sign',rightsEvidence:'',localResearchAllowed:false,scriptKey:'',context:{},contextEvidence:'',geometry:{x:0,y:0,width:1,height:1}};
    return {dir,item,bytes};
}
function request(store,item){const state=store.state();return {manifestSha256:state.manifestSha256,version:state.version,review:item};}
test('saves without licence evidence, reloads and keeps backup',t=>{const {dir,item}=fixture(t),store=new ReviewStore(dir);assert.equal(store.save(request(store,item)).count,1);const original=fs.readFileSync(path.join(dir,'reviews.json'));const reopened=new ReviewStore(dir);assert.deepEqual(reopened.state().reviews,[item]);reopened.save(request(reopened,{...item,decision:'UNCERTAIN'}));assert.deepEqual(fs.readFileSync(path.join(dir,'reviews.previous.json')),original);});
test('stale revision cannot overwrite saved data',t=>{const {dir,item}=fixture(t),store=new ReviewStore(dir),old=request(store,item);store.save(old);assert.throws(()=>store.save({...old,review:{...item,decision:'IRRELEVANT'}}),/changed/);assert.equal(store.state().reviews[0].decision,'SINGLE_SIGN');});
test('rejects changed bytes and invalid geometry',t=>{const {dir,item}=fixture(t),store=new ReviewStore(dir);assert.throws(()=>store.save(request(store,{...item,geometry:{x:0,y:0,width:2,height:1}})),/geometry/);fs.writeFileSync(path.join(dir,'images/original.png'),'changed');assert.throws(()=>store.save(request(store,item)),/checksum/);assert.equal(store.state().reviews.length,0);});
test('existing lock prevents a second writer',t=>{const {dir,item}=fixture(t),store=new ReviewStore(dir);fs.writeFileSync(path.join(dir,'.review-web-save.lock'),'');assert.throws(()=>store.save(request(store,item)),/lock/);assert.equal(store.state().reviews.length,0);});
test('serves review, state, image, save and export on one HTTP origin',async t=>{const {dir,item,bytes}=fixture(t),middleware=reviewWorkspace({pack:dir});const server=http.createServer((req,res)=>middleware(req,res,()=>{res.statusCode=404;res.end();}));await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));t.after(()=>new Promise(resolve=>server.close(resolve)));const base=`http://127.0.0.1:${server.address().port}`;const html=await(await fetch(base+'/review')).text();assert.match(html,/\/review\/api\/state/);assert.match(html,/ArrowRight/);const state=await(await fetch(base+'/review/api/state')).json();assert.deepEqual(Buffer.from(await(await fetch(base+'/review/images/preview.png')).arrayBuffer()),bytes);const payload=JSON.stringify({manifestSha256:state.manifestSha256,version:state.version,review:item});const post=origin=>fetch(base+'/review/api/review',{method:'POST',headers:{origin,'content-type':'application/json'},body:payload});assert.equal((await post('http://other.test')).status,403);assert.equal((await post(base)).status,200);assert.deepEqual((await(await fetch(base+'/review/reviews.json')).json()).reviews,[item]);assert.equal((await fetch(base+'/review/images/unknown.png')).status,404);});
