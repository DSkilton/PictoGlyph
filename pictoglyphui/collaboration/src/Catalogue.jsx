import React,{useEffect,useState} from 'react';
import {api} from './api.js';
import {fields,label} from './fields.js';
import {DraftForm,ObservationEvidence,ObservationImage} from './ObservationView.jsx';

export default function Catalogue({openContributions, client=api}) {
    const [script,setScript]=useState(''),[missingField,setMissingField]=useState(''),[filters,setFilters]=useState({});
    const [page,setPage]=useState(null),[selected,setSelected]=useState(null),[busy,setBusy]=useState(true),[error,setError]=useState(''),[message,setMessage]=useState('');
    useEffect(()=>{
        const controller=new AbortController();setPage(null);setSelected(null);setBusy(true);setError('');setMessage('');
        client.catalogue(filters,controller.signal).then(result=>{if(!controller.signal.aborted){setPage(result);setSelected(result.observations[0]||null);}}).catch(e=>{if(!controller.signal.aborted)setError(e.message);}).finally(()=>{if(!controller.signal.aborted)setBusy(false);});
        return ()=>controller.abort();
    },[filters]);
    async function more() {
        if(!page?.nextAfterId||busy)return;setBusy(true);setError('');
        try{const result=await client.catalogue({...filters,releaseId:page.releaseId,afterId:page.nextAfterId});setPage(old=>({...result,observations:[...old.observations,...result.observations]}));}catch(e){setError(e.message);}finally{setBusy(false);}
    }
    return <><div className="intro"><p>Browse rights-cleared observations and help fill metadata gaps in your specialist area.</p><span className="muted">Published research snapshots</span></div>
        <section className="portal-section"><form className="portal-filter" onSubmit={e=>{e.preventDefault();setFilters({script:script.trim(),missingField});}}><label>Script key<input placeholder="e.g. egyptian-hieroglyphic" value={script} onChange={e=>setScript(e.target.value)}/></label><label>Missing or unverified field<select value={missingField} onChange={e=>setMissingField(e.target.value)}><option value="">All fields</option>{fields.map(f=><option key={f} value={f}>{label(f)}</option>)}</select></label><button disabled={busy}>Apply filters</button><button type="button" disabled={busy} onClick={()=>{setScript('');setMissingField('');setFilters({});}}>Reset</button></form></section>
        {error&&<p className="error" role="alert">{error}</p>}{busy&&<p role="status" className="muted">Loading…</p>}
        <div className="layout"><section className="library"><div className="row spread"><h2>Observations</h2><span className="muted">{page?.observations.length||0} loaded</span></div><div className="library-list">{page?.observations.map(row=><button className="library-item" key={row.id} aria-pressed={selected?.id===row.id} onClick={()=>{setSelected(row);setMessage('');}}><ObservationImage observation={row} client={client}/><span><strong>#{row.sourceObservationId}</strong><small>{row.scriptName||row.scriptKey||'Unknown script'}</small></span></button>)}</div>{!busy&&!page?.observations.length&&<p>{page?.releaseId==null?'No rights-cleared dataset has been published yet. Your account is active; the catalogue will populate after a reviewed release.':'No published observations match.'}</p>}{page?.nextAfterId&&<button disabled={busy} onClick={more}>Load more</button>}</section>
        {selected?<div className="detail-grid" key={selected.id}><section><ObservationEvidence observation={selected} client={client}/></section><section><h2>Suggest metadata</h2><p className="muted">Save an evidence-backed draft, then submit it from your contributions.</p><DraftForm onSave={async(field,draft)=>{await client.create({observationId:selected.id,sourceRevision:selected.sourceRevision,field,draft});setMessage('Draft saved. Review it in My contributions before submitting.');}}/>{message&&<div role="status"><p>{message}</p><button onClick={openContributions}>Open my contributions</button></div>}</section></div>:<section><p className="muted">Select an observation to inspect its evidence.</p></section>}</div></>;
}
