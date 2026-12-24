import React,{useState} from 'react';
import SignImage from '../../src/shared/SignImage.jsx';
import EvidenceAssertions from '../../src/shared/EvidenceAssertions.jsx';
import {useDraft} from './DraftSession.jsx';
import {api} from './api.js';
import {fields,label,valueText,proposedValue} from './fields.js';

export function ObservationImage({observation,large=false,client=api}) {
    return <SignImage src={observation.hasImage ? client.image(observation.id) : null} alt={observation.symbolCode ? 'Published sign '+observation.symbolCode : 'Published sign observation '+observation.sourceObservationId} large={large} unavailable="No cleared image" />;
}

export function ObservationEvidence({observation,client=api,compact=false}) {
    return <>{!compact && <><div className="row spread"><h2>Observation #{observation.sourceObservationId}</h2><span className="portal-badge">Revision {observation.sourceRevision}</span></div>
        <p>{observation.scriptName||observation.scriptKey||'Script not recorded'} · {observation.symbolCode||'Sign not assigned'}</p>
        <ObservationImage key={observation.id} observation={observation} large client={client}/></>}
        <dl><dt>Sign code</dt><dd>{observation.symbolCode || 'Not recorded'}</dd><dt>Release</dt><dd>{observation.releaseKey}</dd><dt>Language</dt><dd>{observation.languageName||'Not recorded'}</dd><dt>Source</dt><dd>{observation.sourceCitation}</dd><dt>Rights</dt><dd>{observation.rightsEvidence}</dd></dl><details><summary>Source fingerprints</summary><dl><dt>Source hash</dt><dd className="hash">{observation.sourceSha256}</dd><dt>Crop hash</dt><dd className="hash">{observation.cropSha256}</dd></dl></details>
        <h3>Published metadata assertions</h3><EvidenceAssertions items={observation.metadataAssertions?.map(a => {
            if (!['date_from','date_to'].includes(a.field) || !Number.isInteger(a.value) || a.value===0) return a;
            return {...a,value:Math.abs(a.value)+(a.value<0?' BCE':' CE')};
        })} label={label} statusLabel={label} valueText={valueText} emptyMessage="No assertions in this published revision." />
        <p className="portal-notice">Contributions are separate assertions. They never overwrite this source revision or automatically approve data for training.</p></>;
}

export function DraftForm({draftKey,initial,onSave,buttonLabel='Save draft',fixedField=null,onCancel}) {
    const {value:form,update,clear,dirty} = useDraft(draftKey,{
        field:fixedField || initial?.field || 'material',
        value:initial?.proposedValue == null ? '' : String(initial.proposedValue),
        unknown:initial != null && initial.proposedValue == null,
        rationale:initial?.rationale || '',
        confidence:initial?.confidence || 'MODERATE',
        citations:initial?.citations?.length ? initial.citations : [{citation:'',locator:''}]
    });
    const {field,value,unknown,rationale,confidence,citations} = form;
    const [busy,setBusy]=useState(false),[error,setError]=useState('');
    function updateCitation(index,key,val) {update({citations:citations.map((item,i)=>i===index?{...item,[key]:val}:item)});}
    async function submit(e) {
        e.preventDefault();setBusy(true);setError('');
        try {
            if (!rationale.trim() || citations.some(c => !c.citation.trim())) throw new Error('Add reasoning and a source for each citation.');
            await onSave(field,{proposedValue:proposedValue(field,value,unknown),rationale:rationale.trim(),confidence,citations:citations.map(c=>({citation:c.citation.trim(),locator:c.locator?.trim()||null}))});
            clear();
        }
        catch(e){setError(e.message);}finally{setBusy(false);}
    }
    return <form className="portal-form" onSubmit={submit}>
        <fieldset disabled={busy} className="pg-form-body">
        {dirty && <small role="status">Unsaved edits stay here until you refresh or leave this workspace. <button type="button" onClick={clear}>Discard edits</button></small>}
        <label>Metadata field<select disabled={!!fixedField||busy} value={field} onChange={e=>update({field:e.target.value})}>{fields.map(f=><option key={f} value={f}>{label(f)}</option>)}</select></label>
        <label>Proposed value<input disabled={unknown||busy} required={!unknown} maxLength={2000} value={value} onChange={e=>update({value:e.target.value})}/></label>
        <label className="portal-check"><input type="checkbox" checked={unknown} onChange={e=>update({unknown:e.target.checked})}/>Explicitly unknown or not established</label>
        <label>Rationale<textarea required maxLength={8000} value={rationale} onChange={e=>update({rationale:e.target.value})}/></label>
        <label>Confidence<select value={confidence} onChange={e=>update({confidence:e.target.value})}>{['UNKNOWN','LOW','MODERATE','HIGH'].map(c=><option key={c} value={c}>{label(c)}</option>)}</select></label>
        {citations.map((item,i)=><fieldset key={i}><legend>Evidence {i+1}</legend><label>Publication or source citation<textarea required maxLength={4000} value={item.citation} onChange={e=>updateCitation(i,'citation',e.target.value)}/></label><label>Page, catalogue ID or locator<input maxLength={1000} value={item.locator||''} onChange={e=>updateCitation(i,'locator',e.target.value)}/></label>{citations.length>1&&<button type="button" disabled={busy} onClick={()=>update({citations:citations.filter((_,j)=>j!==i)})}>Remove citation</button>}</fieldset>)}
        <div className="portal-actions"><button type="button" disabled={busy||citations.length>=10} onClick={()=>update({citations:[...citations,{citation:'',locator:''}]})}>Add citation</button><button className="portal-primary" disabled={busy}>{busy?'Saving…':buttonLabel}</button>{onCancel&&<button type="button" disabled={busy} onClick={()=>{clear();onCancel();}}>Cancel</button>}</div>
        </fieldset>
        {error&&<p role="alert" className="error">{error}</p>}
    </form>;
}
