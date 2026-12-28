export function availableModel(data) {
    if (data?.ready!==true || data.script!=='Hiragana' || data.model!=='GlyphCNN' ||
        typeof data.version!=='string' || !/^[a-zA-Z0-9._-]{1,64}$/.test(data.version) ||
        !Number.isInteger(data.classes) || data.classes<3 || data.classes>4096) return null;
    const {model,version,script,classes,labels}=data;
    if (labels!==undefined && (!Array.isArray(labels) || labels.length!==classes || new Set(labels).size!==classes ||
        labels.some(label=>typeof label!=='string' || !label.trim() || label.length>96))) return null;
    return {model,version,script,classes,labels};
}

export function linkedStudy(report,model) {
    if (!model || !/^[a-f0-9]{16}$/.test(model.version)) return null;
    return report?.archive?.find(row=>row.export?.format==='pictoglyph-glyphcnn-rgb64-v1' &&
        typeof row.export.modelSha256==='string' && /^[a-f0-9]{64}$/.test(row.export.modelSha256) &&
        row.export.modelSha256.slice(0,16)===model.version) ?? null;
}

export function photoAttempt(model,source,expected,crop,items,error) {
    const {version,script}=model;
    const {x,y,turn,zoom}=crop;
    const candidates=items?.map(({label,score})=>({label,score})) ?? [];
    const rank=expected && candidates.length ? candidates.findIndex(item=>item.label===expected)+1 : null;
    return {version,script,source,expected:expected||null,rank,crop:{x,y,turn,zoom},candidates,error:error||null};
}

export function attemptOutcome({error,rank}) {
    if (error) return 'Error';
    if (rank===null) return 'Unlabelled';
    if (rank===0) return 'Outside top 3';
    return 'Rank '+rank;
}

export function savePhotoLog(attempts) {
    const data={format:'pictoglyph-photo-attempts-v1',scope:'Exploratory attempts. Multiple attempts can refer to one photograph.',attempts};
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
    const link=document.createElement('a');
    link.href=url;
    link.download='PictoGlyph-photo-attempts.json';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1500);
}
