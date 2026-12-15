import React,{useState} from 'react';
import {api} from './api.js';
import {fields,label,valueText,proposedValue} from './fields.js';

export function ObservationImage({observation,large=false}) {
    const [failed,setFailed]=useState(false);
    return <div className={large?'crop large':'crop'}>{observation.hasImage&&!failed?<img src={api.image(observation.id)} alt={observation.symbolCode?'Published sign '+observation.symbolCode:'Published sign observation '+observation.sourceObservationId} loading={large?'eager':'lazy'} onError={()=>setFailed(true)}/>:<span className="muted">No cleared image</span>}</div>;
}

export function ObservationEvidence({observation}) {
    return <><div className="row spread"><h2>Observation #{observation.sourceObservationId}</h2><span className="portal-badge">Revision {observation.sourceRevision}</span></div>
        <p>{observation.scriptName||observation.scriptKey||'Script not recorded'} · {observation.symbolCode||'Sign not assigned'}</p>
        <ObservationImage key={observation.id} observation={observation} large/>
        <dl><dt>Release</dt><dd>{observation.releaseKey}</dd><dt>Language</dt><dd>{observation.languageName||'Not recorded'}</dd><dt>Source</dt><dd>{observation.sourceCitation}</dd><dt>Rights</dt><dd>{observation.rightsEvidence}</dd><dt>Source hash</dt><dd className="hash">{observation.sourceSha256}</dd><dt>Crop hash</dt><dd className="hash">{observation.cropSha256}</dd></dl>
        <h3>Published metadata assertions</h3><div className="portal-assertions">{observation.metadataAssertions?.length?observation.metadataAssertions.map((item,i)=><article key={i}><div className="row spread"><strong>{label(item.field)}</strong><span className="muted">{label(item.status)}</span></div><p>{valueText(item.value)}</p><small>{item.scope&&item.scope+' · '}{item.evidence}</small></article>):<p className="muted">No assertions in this published revision.</p>}</div>
        <p className="portal-notice">Contributions are separate assertions. They never overwrite this source revision or automatically approve data for training.</p></>;
}

export function DraftForm({initial,onSave,buttonLabel='Save draft',fixedField=null,onCancel}) {
    const [field,setField]=useState(fixedField||initial?.field||'material'),[value,setValue]=useState(initial?.proposedValue==null?'':String(initial.proposedValue)),[unknown,setUnknown]=useState(initial!=null&&initial.proposedValue==null);
    const [rationale,setRationale]=useState(initial?.rationale||''),[confidence,setConfidence]=useState(initial?.confidence||'MODERATE'),[citations,setCitations]=useState(initial?.citations?.length?initial.citations:[{citation:'',locator:''}]);
    const [busy,setBusy]=useState(false),[error,setError]=useState('');
    function updateCitation(index,key,val) {setCitations(old=>old.map((item,i)=>i===index?{...item,[key]:val}:item));}
    async function submit(e) {
        e.preventDefault();setBusy(true);setError('');
        try {await onSave(field,{proposedValue:proposedValue(field,value,unknown),rationale:rationale.trim(),confidence,citations:citations.map(c=>({citation:c.citation.trim(),locator:c.locator?.trim()||null}))});}
        catch(e){setError(e.message);}finally{setBusy(false);}
    }
    return <form className="portal-form" onSubmit={submit}>
        <label>Metadata field<select disabled={!!fixedField||busy} value={field} onChange={e=>setField(e.target.value)}>{fields.map(f=><option key={f} value={f}>{label(f)}</option>)}</select></label>
        <label>Proposed value<input disabled={unknown||busy} required={!unknown} maxLength={2000} value={value} onChange={e=>setValue(e.target.value)}/></label>
        <label className="portal-check"><input type="checkbox" checked={unknown} onChange={e=>setUnknown(e.target.checked)}/>Explicitly unknown or not established</label>
        <label>Rationale<textarea required maxLength={8000} value={rationale} onChange={e=>setRationale(e.target.value)}/></label>
        <label>Confidence<select value={confidence} onChange={e=>setConfidence(e.target.value)}>{['UNKNOWN','LOW','MODERATE','HIGH'].map(c=><option key={c} value={c}>{label(c)}</option>)}</select></label>
        {citations.map((item,i)=><fieldset key={i}><legend>Evidence {i+1}</legend><label>Publication or source citation<textarea required maxLength={4000} value={item.citation} onChange={e=>updateCitation(i,'citation',e.target.value)}/></label><label>Page, catalogue ID or locator<input maxLength={1000} value={item.locator||''} onChange={e=>updateCitation(i,'locator',e.target.value)}/></label>{citations.length>1&&<button type="button" disabled={busy} onClick={()=>setCitations(old=>old.filter((_,j)=>j!==i))}>Remove citation</button>}</fieldset>)}
        <div className="portal-actions"><button type="button" disabled={busy||citations.length>=10} onClick={()=>setCitations(old=>[...old,{citation:'',locator:''}])}>Add citation</button><button className="portal-primary" disabled={busy}>{busy?'Saving…':buttonLabel}</button>{onCancel&&<button type="button" disabled={busy} onClick={onCancel}>Cancel</button>}</div>
        {error&&<p role="alert" className="error">{error}</p>}
    </form>;
}
