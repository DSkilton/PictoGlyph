import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';

const here = path.dirname(fileURLToPath(import.meta.url));
const decisions = new Set(['SINGLE_SIGN', 'MULTIPLE_SIGNS', 'IRRELEVANT', 'UNCERTAIN']);
const fields = new Set(['style', 'material', 'region', 'period', 'site']);
const sha = data => createHash('sha256').update(data).digest('hex');
const encode = value => Buffer.from(JSON.stringify(value, null, 2) + '\n');
const limit = 32 * 1024 * 1024;
function checkedFile(root, relative) {
    if (typeof relative !== 'string' || path.isAbsolute(relative) || relative.includes('\\') || relative.split('/').some(p => !p || p === '.' || p === '..')) throw Error('Invalid queue file path');
    const target = fs.realpathSync(path.join(root, relative));
    const rel = path.relative(root, target);
    if (!rel || rel === '..' || rel.startsWith('..' + path.sep) || path.isAbsolute(rel) || !fs.statSync(target).isFile()) throw Error('Queue file outside directory');
    return target;
}
function safeRead(root, relative, max = limit) {
    const file = checkedFile(root, relative);
    if (fs.statSync(file).size > max) throw Error('Queue file too large');
    return fs.readFileSync(file);
}
function atomicWrite(file, data) {
    const temp = path.join(path.dirname(file), `.review-${randomUUID()}.tmp`);
    let fd;
    try {
        fd = fs.openSync(temp, 'wx', 0o600);
        fs.writeFileSync(fd, data);
        fs.fsyncSync(fd);
        fs.closeSync(fd); fd = undefined;
        fs.renameSync(temp, file);
    } finally {
        if (fd !== undefined) fs.closeSync(fd);
        if (fs.existsSync(temp)) fs.unlinkSync(temp);
    }
}
function regularOrMissing(file) {
    try { if (!fs.lstatSync(file).isFile()) throw Error('Review file must be a regular file'); }
    catch (e) { if (e.code !== 'ENOENT') throw e; }
}
export class ReviewStore {
    constructor(pack) {
        this.pack = fs.realpathSync(pack);
        const raw = safeRead(this.pack, 'manifest.json', 64 * 1024 * 1024);
        this.hash = sha(raw);
        const manifest = JSON.parse(raw);
        if (manifest.status !== 'REVIEW_QUEUE_NOT_TRAINING' || !Array.isArray(manifest.records) || !manifest.records.length) throw Error('Not a prepared review queue');
        this.rows = new Map(manifest.records.map(r => [r.record_id, r]));
        if (this.rows.size !== manifest.records.length) throw Error('Duplicate manifest IDs');
        this.images = new Map(manifest.records.map(r => [r.review_image, r]));
        this.file = path.join(this.pack, 'reviews.json');
        this.backup = path.join(this.pack, 'reviews.previous.json');
        this.lock = path.join(this.pack, '.review-web-save.lock');
    }
    current() {
        regularOrMissing(this.file); regularOrMissing(this.backup);
        const raw = fs.existsSync(this.file) ? fs.readFileSync(this.file) : encode({manifestSha256: this.hash, reviews: []});
        const data = JSON.parse(raw);
        if (data.manifestSha256 !== this.hash || !Array.isArray(data.reviews)) throw Error('Reviews do not match queue');
        const ids = new Set();
        for (const r of data.reviews) {
            if (!this.rows.has(r.recordId) || ids.has(r.recordId) || !decisions.has(r.decision)) throw Error('Invalid existing review ID or decision');
            ids.add(r.recordId);
        }
        return {raw, data, version: sha(raw)};
    }
    state() { const {data, version} = this.current(); return {...data, version, queue: path.basename(this.pack), rows: [...this.rows.values()]}; }
    preview(relative) {
        const row = this.images.get(relative);
        if (!row) throw Error('Unknown preview');
        const bytes = safeRead(this.pack, relative);
        if (sha(bytes) !== row.review_image_sha256) throw Error('Preview checksum changed');
        return bytes;
    }
    validate(item) {
        const row = this.rows.get(item?.recordId);
        if (!row || !decisions.has(item.decision)) throw Error('Unknown record or decision');
        for (const [k, max] of Object.entries({reviewer:255,evidence:2000,rightsEvidence:2000,scriptKey:255,contextEvidence:2000})) {
            const value = item[k] ?? '';
            if (typeof value !== 'string' || value.length > max || (['reviewer','evidence'].includes(k) && !value.trim())) throw Error(`Invalid ${k}`);
        }
        if (typeof item.localResearchAllowed !== 'boolean' || (item.localResearchAllowed && !item.rightsEvidence?.trim())) throw Error('Invalid permission evidence');
        const context = item.context ?? {};
        if (!context || Array.isArray(context) || typeof context !== 'object' || Object.entries(context).some(([k,v]) => !fields.has(k) || typeof v !== 'string' || !v.trim() || v.length>1000) || (Object.keys(context).length && !item.contextEvidence?.trim())) throw Error('Invalid context evidence');
        const g = item.geometry;
        if (!g || !['x','y','width','height'].every(k=>Number.isSafeInteger(g[k])) || g.x<0 || g.y<0 || g.width<1 || g.height<1 || g.x+g.width>row.width || g.y+g.height>row.height || (item.decision==='SINGLE_SIGN' && g.width*g.height>4000000)) throw Error('Invalid crop geometry');
        this.preview(row.review_image);
        if (sha(safeRead(this.pack, row.original_image)) !== row.image_sha256) throw Error('Original image checksum changed');
    }
    save(request) {
        let fd;
        try { fd = fs.openSync(this.lock, 'wx', 0o600); }
        catch (e) { if (e.code==='EEXIST') { const conflict=Error('Another save is in progress or a stale save lock exists. Do not remove it while a review server is running.'); conflict.status=409; throw conflict; } throw e; }
        try {
            const {raw,data,version} = this.current();
            if (request?.manifestSha256 !== this.hash || request?.version !== version || sha(safeRead(this.pack,'manifest.json',64*1024*1024))!==this.hash) { const error=Error('Queue or reviews changed. Reload before saving.');error.status=409;throw error; }
            this.validate(request.review);
            const items = new Map(data.reviews.map(r=>[r.recordId,r])); items.set(request.review.recordId, request.review);
            const next = encode({manifestSha256:this.hash,reviews:[...items.values()]});
            if (fs.existsSync(this.file)) atomicWrite(this.backup,raw);
            atomicWrite(this.file,next);
            return {version:sha(next),count:items.size};
        } finally { fs.closeSync(fd); fs.unlinkSync(this.lock); }
    }
}
function discover(root) {
    if (process.env.PICTOGLYPH_REVIEW_PACK) return process.env.PICTOGLYPH_REVIEW_PACK;
    const queues = fs.readdirSync(root,{withFileTypes:true}).filter(e=>e.isDirectory() && /^multiscript-review-[\w-]+$/.test(e.name) && fs.existsSync(path.join(root,e.name,'manifest.json'))).map(e=>e.name).sort();
    if (!queues.length) throw Error('No prepared review queue found under research/experiments');
    return path.join(root,queues.at(-1));
}
export function reviewWorkspace({pack, root=path.resolve(here,'../research/experiments')}={}) {
    let store;
    return async (req,res,next)=>{
        const route = (req.url || '').split('?')[0];
        if (route !== '/review' && !route.startsWith('/review/')) return next();
        const send=(code,body,type='application/json; charset=utf-8')=>{res.statusCode=code;res.setHeader('Content-Type',type);res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');res.end(body);};
        const fail=(code,error)=>send(code,encode({error}));
        const host=req.headers.host||'';
        if (!/^(?:localhost|127\.0\.0\.1)(?::\d+)?$/.test(host) || (req.headers.origin && req.headers.origin!==`http://${host}`) || ['cross-site','same-site'].includes(req.headers['sec-fetch-site']) || !['127.0.0.1','::1','::ffff:127.0.0.1'].includes(req.socket.remoteAddress)) return fail(403,'Local same-origin requests only');
        try {
            if (req.method==='GET' && (route==='/review'||route==='/review/')) return send(200,fs.readFileSync(path.join(here,'review.html')),'text/html; charset=utf-8');
            if (!store) store=new ReviewStore(pack||discover(root));
            if(req.method==='GET'){
                if(route==='/review/api/state')return send(200,encode(store.state()));
                if(route==='/review/reviews.json')return send(200,store.current().raw);
                if(route.startsWith('/review/images/') && store.images.has(route.slice(8)))return send(200,store.preview(route.slice(8)),'image/png');
                return fail(404,'Unknown review route');
            }
            if(req.method!=='POST'||route!=='/review/api/review')return fail(405,'Unsupported method');
            if(req.headers.origin!==`http://${host}` || req.headers['content-type']?.split(';')[0]!=='application/json')return fail(403,'Same-origin JSON required');
            const size=Number(req.headers['content-length']);
            if(!Number.isSafeInteger(size)||size<1||size>65536)return fail(400,'Invalid request size');
            const chunks=[];let count=0;
            for await(const chunk of req){count+=chunk.length;if(count>65536)return fail(400,'Request too large');chunks.push(chunk);}
            return send(200,encode(store.save(JSON.parse(Buffer.concat(chunks)))));
        }catch(e){return fail(e.status||500,e.message||'Review operation failed');}
    };
}
