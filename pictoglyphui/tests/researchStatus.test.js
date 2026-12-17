import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import {createHash} from 'node:crypto';
import {researchSnapshot,researchStatus} from '../researchStatus.js';

async function fixture(t){const root=await fs.mkdtemp(path.join(os.tmpdir(),'pg-status-'));t.after(()=>fs.rm(root,{recursive:true,force:true}));return root;}
async function write(root,name,file,value){const dir=path.join(root,name);await fs.mkdir(dir,{recursive:true});await fs.writeFile(path.join(dir,file),typeof value==='string'?value:JSON.stringify(value));}
test('reports the pinned incomplete inventory without reading its CSV',async t=>{
    const root=await fixture(t);
    await write(root,'library-coverage-001','inventory.csv','123456');await write(root,'library-coverage-002','inventory.csv','new');
    await write(root,'mvp-workflow-001','workflow.json',{status:'RUNNING',stages:{audit:{status:'CHECKING_EXISTING',path:'/mnt/e/research/experiments/library-coverage-001'}}});
    const data=await researchSnapshot(root);assert.equal(data.audit.name,'library-coverage-001');assert.equal(data.audit.inventoryBytes,6);assert.equal(data.audit.complete,false);assert.equal(data.workflow.lockPresent,false);
});
test('completed summary and queue counts are read independently',async t=>{
    const root=await fixture(t);
    await write(root,'library-coverage-001','inventory.csv','header');await write(root,'library-coverage-001','issues.json',[]);
    await write(root,'library-coverage-001','summary.json',{status:'LIBRARY_COVERAGE_AUDIT',filesystem_files_examined:9,unique_hashed_images:7,unique_hashed_images_with_indexed_vector:3,collections:{scripts:{hashed_image:8}}});
    await write(root,'eligible-embeddings-workflow-001','queue.sqlite3','not opened');await write(root,'eligible-embeddings-workflow-001','summary.json',{records:4,new_this_invocation:2});
    const data=await researchSnapshot(root);assert.equal(data.audit.complete,true);assert.equal(data.audit.unique,7);assert.equal(data.queues[0].records,4);assert.ok(data.queues[0].modified);
});
test('review counts require matching manifest, permission evidence is only a recorded decision',async t=>{
    const root=await fixture(t);const pack='multiscript-review-1';const manifest=JSON.stringify({records:[{record_id:'1',collection:'hebrew'}]});const sha=createHash('sha256').update(manifest).digest('hex');
    await write(root,pack,'manifest.json',manifest);await write(root,pack,'reviews.json',{manifestSha256:'wrong',reviews:[{recordId:'1',decision:'SINGLE_SIGN'}]});
    assert.deepEqual((await researchSnapshot(root)).review.collections,[]);
    await write(root,pack,'reviews.json',{manifestSha256:sha,reviews:[{recordId:'1',decision:'SINGLE_SIGN'}]});await write(root,pack,'licence-registry.json',{manifestSha256:sha,entries:[{collection:'hebrew',decision:'PENDING',licence:'CC BY 4.0',candidate_count:1}]});
    const data=await researchSnapshot(root);assert.equal(data.review.collections[0].counts.SINGLE_SIGN,1);assert.equal(data.rights[0].decision,'PENDING');
});
test('HTTP endpoint permits local reads and rejects writes and cross-origin access',async t=>{
    const root=await fixture(t);const middleware=researchStatus({root});const server=http.createServer((req,res)=>middleware(req,res,()=>{res.statusCode=404;res.end();}));await new Promise(r=>server.listen(0,'127.0.0.1',r));t.after(()=>new Promise(r=>server.close(r)));const url=`http://127.0.0.1:${server.address().port}/api/research/status`;
    assert.equal((await fetch(url)).status,200);assert.equal((await fetch(url,{method:'POST'})).status,405);assert.equal((await fetch(url,{headers:{origin:'https://example.com'}})).status,403);assert.equal((await fetch(url+'/anything')).status,404);
});
