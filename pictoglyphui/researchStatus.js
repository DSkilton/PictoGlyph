import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const MAX_JSON = 16 * 1024 * 1024;
async function file(root, ...parts) {
    try {
        const target = path.join(root, ...parts);
        const st = await fs.lstat(target);
        if (!st.isFile() || st.isSymbolicLink()) return null;
        const real = await fs.realpath(target);
        const rel = path.relative(root, real);
        if (rel.startsWith('..' + path.sep) || path.isAbsolute(rel)) return null;
        return {target, bytes: st.size, modified: st.mtime.toISOString()};
    } catch (e) { if (e.code === 'ENOENT') return null; throw e; }
}
async function json(root, ...parts) {
    const info = await file(root, ...parts);
    if (!info || info.bytes > MAX_JSON) return null;
    try { return JSON.parse(await fs.readFile(info.target, 'utf8')); }
    catch (e) { if (e instanceof SyntaxError || e.code === 'ENOENT') return null; throw e; }
}
const nameOf = value => typeof value === 'string' ? value.split(/[\\/]/).at(-1) : null;
const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
const pickCounts = obj => Object.fromEntries(Object.entries(obj || {}).filter(([,v]) => count(v) !== null));
export async function researchSnapshot(root) {
    try { root = await fs.realpath(root); } catch (e) { if (e.code === 'ENOENT') return {available:false}; throw e; }
    const entries = await fs.readdir(root, {withFileTypes:true});
    const names = entries.filter(e => e.isDirectory() && !e.isSymbolicLink()).map(e=>e.name).sort().reverse();
    const latest = prefix => names.find(n=>n.startsWith(prefix));
    const workflowName = latest('mvp-workflow-');
    const workflow = workflowName ? await json(root,workflowName,'workflow.json') : null;
    const pinned = nameOf(workflow?.stages?.audit?.path);
    const auditName = pinned && names.includes(pinned) && pinned.startsWith('library-coverage-') ? pinned : latest('library-coverage-');
    const auditReport = auditName ? await json(root,auditName,'summary.json') : null;
    const issueFile = auditName ? await file(root,auditName,'issues.json') : null;
    const inventory = auditName ? await file(root,auditName,'inventory.csv') : null;
    const audit = auditReport?.status === 'LIBRARY_COVERAGE_AUDIT' && issueFile && inventory ? {complete:true, files:count(auditReport.filesystem_files_examined), unique:count(auditReport.unique_hashed_images), matched:count(auditReport.unique_hashed_images_with_indexed_vector), counts:pickCounts(auditReport.counts), collections:Object.entries(auditReport.collections||{}).map(([name,counts])=>({name,counts:pickCounts(counts)})), issues:count(auditReport.issues)} : {complete:false};
    const queueName = nameOf(workflow?.stages?.['image-embeddings']?.queue);
    const queueNames = names.filter(n=>n.startsWith('eligible-embeddings-'));
    const queues = await Promise.all(queueNames.slice(0,20).map(async name=>{
        const r=await json(root,name,'summary.json');
        const db=await file(root,name,'queue.sqlite3');
        return {name,records:count(r?.records),added:count(r?.new_this_invocation),issues:pickCounts(r?.issue_counts),modified:db?.modified??null,selected:name===queueName};
    }));
    const pack = latest('multiscript-review-');
    const manifest = pack ? await json(root,pack,'manifest.json') : null;
    const reviews = pack ? await json(root,pack,'reviews.json') : null;
    const reviewCounts = new Map();
    const manifestFile = pack ? await file(root,pack,'manifest.json') : null;
    const manifestHash = manifestFile && manifestFile.bytes<=MAX_JSON ? createHash('sha256').update(await fs.readFile(manifestFile.target)).digest('hex') : null;
    const reviewValid = !!manifestHash && reviews?.manifestSha256===manifestHash;
    if (manifest?.records && reviews?.reviews && reviewValid) {
        const lookup = new Map(manifest.records.map(r=>[r.record_id,r.collection]));
        for (const r of reviews.reviews) {
            const name=lookup.get(r.recordId); if (!name) continue;
            const c=reviewCounts.get(name)||{}; c[r.decision]=(c[r.decision]||0)+1; reviewCounts.set(name,c);
        }
    }
    const registryName = nameOf(workflow?.stages?.['effective-registry']?.path);
    const nextRegistry = latest('metadata-rights-');
    const enrichment = nextRegistry ? await json(root,nextRegistry,'summary.json') : null;
    let registry = enrichment?.status==='METADATA_RIGHTS_CANDIDATES' ? await json(root,nextRegistry,'licence-registry-next.json') : null;
    let registrySource = registry ? nextRegistry : null;
    if (!registry && workflowName && registryName && /^licence-registry-[\w-]+\.json$/.test(registryName)) { registry=await json(root,workflowName,registryName); registrySource=workflowName; }
    if (!registry && pack) { registry=await json(root,pack,'licence-registry-approved.json') || await json(root,pack,'licence-registry.json'); registrySource=pack; }
    const rights = ((registry?.manifestSha256===manifestHash ? registry.entries : [])||[]).map(e=>({collection:e.collection,decision:e.decision,licence:e.licence,candidates:count(e.candidate_count),notes:e.notes}));
    const enrichmentName=nextRegistry;
    const stageRows=Object.entries(workflow?.stages||{}).map(([name,r])=>({name,status:r.status,reason:r.reason||null,exitCode:r.exit_code??null}));
    const workflowInfo=workflowName ? await file(root,workflowName,'workflow.json') : null;
    const lock=await file(root,'.mvp-workflow.lock');
    return {available:true,observedAt:new Date().toISOString(),audit:{name:auditName??null,inventoryBytes:inventory?.bytes??null,modified:inventory?.modified??null,...audit},workflow:{name:workflowName??null,status:workflow?.status??null,modified:workflowInfo?.modified??null,lockPresent:!!lock,stages:stageRows},queues,review:{pack:pack??null,total:manifest?.records?.length??null,valid:reviewValid,collections:[...reviewCounts].map(([name,counts])=>({name,counts}))},rights,registrySource,enrichment:enrichment?{name:enrichmentName,records:count(enrichment.records),coverage:enrichment.coverage,issues:count(enrichment.issues),approvals:enrichment.approvals}:null};
}
export function researchStatus({root=path.resolve(here,'../research/experiments')}={}) {
    return async (req,res,next)=>{
        if ((req.url||'').split('?')[0]!=='/api/research/status') return next();
        const send=(status,body)=>{res.statusCode=status;res.setHeader('Content-Type','application/json; charset=utf-8');res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');res.end(JSON.stringify(body));};
        const host=req.headers.host||'';
        if (!/^(?:localhost|127\.0\.0\.1)(?::\d+)?$/.test(host) || (req.headers.origin && req.headers.origin!==`http://${host}`) || ['cross-site','same-site'].includes(req.headers['sec-fetch-site']) || !['127.0.0.1','::1','::ffff:127.0.0.1'].includes(req.socket.remoteAddress)) return send(403,{error:'Local same-origin requests only'});
        if(req.method!=='GET') return send(405,{error:'Read-only status'});
        try { return send(200,await researchSnapshot(root)); } catch { return send(500,{error:'Cannot read local research reports'}); }
    };
}
