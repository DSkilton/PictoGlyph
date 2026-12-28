import {centreCrop, drawCrop, fitImage, jpegCrop, validatePrediction} from './imageMatcher.js';

export const maxFileBytes = 12*1024*1024;
const packFormat = 'pictoglyph-validation-v1';
const invalid = message=>{throw new Error(message);};
const text = value=>typeof value==='string' && value.length<=96 && !/[\x00-\x1f\x7f-\x9f]/.test(value);
const version = value=>typeof value==='string' && /^[A-Za-z0-9_.-]{1,64}$/.test(value);
const rows = list=>Array.isArray(list) && list.length>=1 && list.length<=32 &&
    list.every(row=>typeof row?.key==='string' && /^[a-f0-9]{16}$/.test(row.key) && text(row.label)) &&
    new Set(list.map(row=>row.key)).size===list.length;

function png(encoded) {
    const error='Use PNG validation samples up to 640 pixels on each side.';
    if (typeof encoded!=='string' || encoded.length>2*1024*1024 || !encoded.startsWith('iVBORw0KGgo')) invalid(error);
    let binary;
    try { binary=atob(encoded); } catch { invalid(error); }
    const bytes=Uint8Array.from(binary,c=>c.charCodeAt(0));
    if (bytes.length<33 || binary.slice(12,16)!=='IHDR') invalid(error);
    const view=new DataView(bytes.buffer);
    const width=view.getUint32(16),height=view.getUint32(20);
    if (!width || !height || width>640 || height>640) invalid(error);
    return new Blob([bytes],{type:'image/png'});
}

export async function decodeSample(row) {
    const blob=png(row.image);
    try { return await createImageBitmap(blob); }
    catch { invalid('One of the manuscript images cannot be decoded. Recreate the validation file.'); }
}

export async function openPack(data,model,signal) {
    if (!model || !version(model.version) || model.version!==data?.version)
        invalid('Connect the matching Hiragana model before opening this image pack.');
    if (data?.format!==packFormat || !rows(data.samples)) invalid('Choose a PictoGlyph validation file with 1 to 32 distinct samples.');
    const samples=[];
    for (const {key,label,image} of data.samples) {
        signal?.throwIfAborted();
        const decoded=await decodeSample({image});
        decoded.close();
        samples.push({key,label,image});
    }
    return {format:packFormat,version:model.version,samples};
}

function result(crop,expected) {
    if (typeof crop?.error==='string' && !crop.candidates) return {error:'Crop unavailable'};
    const candidates=crop?.candidates;
    if (!Array.isArray(candidates) || candidates.length!==3 ||
        !candidates.every((candidate,i)=>text(candidate?.label) && candidate.label.trim() &&
            Number.isFinite(candidate.score) && candidate.score>=0 && candidate.score<=1 && (!i || candidate.score<=candidates[i-1].score)) ||
        new Set(candidates.map(row=>row.label)).size!==3) invalid('Three distinct, ranked model suggestions are required for each crop.');
    return {candidates:candidates.map(({label,score})=>({label,score})),rank:expected?candidates.findIndex(c=>c.label===expected)+1:null};
}

export function checkedResults(data) {
    if (data?.partition!=='validation' || data.source!=='hiragana-v1-approved' || !version(data.version) ||
        !Number.isInteger(data.classes) || data.classes<3 || data.classes>4096 || !rows(data.items))
        invalid('Open a PictoGlyph validation result or an approved manuscript pack.');
    const items=data.items.map(({key,label,fit,centre},index)=>({index,key,label,fit:result(fit,label),centre:result(centre,label)}));
    const stats=mode=>({
        first:items.filter(r=>r[mode].rank===1).length,
        topThree:items.filter(r=>r[mode].rank>0).length,
        errors:items.filter(r=>r[mode].error).length,
        unlabelled:items.filter(r=>!r.label).length
    });
    const pairs=items.filter(r=>r.label && !r.fit.error && !r.centre.error);
    return {
        source:'hiragana-v1-approved', partition:'validation', version:data.version, classes:data.classes,
        renderer:['browser','pillow'].includes(data.renderer)?data.renderer:'unspecified',
        procedure:'Whole sign and centre crop. Each uses a 384 px JPEG. Totals include errors and unlabelled records.',
        attempted:items.length, fit:stats('fit'), centre:stats('centre'), paired:pairs.length,
        changedFirstChoice:pairs.filter(r=>r.fit.candidates[0].label!==r.centre.candidates[0].label).length,
        fitOnlyTopThree:pairs.filter(r=>r.fit.rank>0 && r.centre.rank===0).length,
        centreOnlyTopThree:pairs.filter(r=>r.centre.rank>0 && r.fit.rank===0).length,
        items
    };
}

function delay(ms,signal) {
    return new Promise((resolve,reject)=>{
        const id=setTimeout(()=>{signal.removeEventListener('abort',cancel);resolve();},ms);
        function cancel() { clearTimeout(id);reject(signal.reason); }
        signal.addEventListener('abort',cancel,{once:true});
    });
}

export async function runComparison(pack,model,service,signal,progress) {
    const current=await service.recogniser(signal);
    signal.throwIfAborted();
    if (!current?.ready || !model || current.version!==pack.version ||
        ['version','model','script','classes'].some(key=>current[key]!==model[key]))
        invalid('Model details changed. Reopen Photo and check the version.');
    const canvas=document.createElement('canvas');
    canvas.width=canvas.height=384;
    const items=[];
    let last;
    for (const row of pack.samples) {
        signal.throwIfAborted();
        const record={key:row.key,label:row.label};
        const image=await decodeSample(row);
        try {
            for (const [mode,crop] of [['fit',fitImage(image)],['centre',centreCrop]]) {
                signal.throwIfAborted();
                drawCrop(canvas,image,crop);
                const jpeg=await jpegCrop(canvas);
                signal.throwIfAborted();
                if (last!==undefined) await delay(Math.max(0,2100-(performance.now()-last)),signal);
                signal.throwIfAborted();
                last=performance.now();
                try {
                    const data=await service.recognise(jpeg,signal);
                    record[mode]=result({candidates:validatePrediction(model,data)},row.label);
                } catch (error) {
                    if (error.status!==422) throw error;
                    record[mode]={error:'Crop rejected'};
                }
                signal.throwIfAborted();
                progress(2*items.length+(mode==='fit'?1:2));
            }
        } finally {image.close();}
        items.push(record);
    }
    return checkedResults({renderer:'browser',version:model.version,classes:model.classes,source:'hiragana-v1-approved',partition:'validation',items});
}
