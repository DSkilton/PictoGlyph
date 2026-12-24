import React,{useEffect,useState} from 'react';
import {api} from './api.js';
import {label,valueText} from './fields.js';
import {DraftForm,ObservationEvidence} from './ObservationView.jsx';

function Summary({row}) {
    return <><div className="row spread"><strong>#{row.id} · {label(row.field)}</strong><span className="portal-badge">{label(row.state)}</span></div><p>Observation #{row.sourceObservationId} · source revision {row.sourceRevision} · release {row.releaseKey}</p><dl><dt>Proposed value</dt><dd>{valueText(row.proposedValue)}</dd><dt>Confidence</dt><dd>{label(row.confidence)}</dd><dt>Revision</dt><dd>{row.revision}</dd><dt>Rationale</dt><dd>{row.rationale}</dd></dl><h3>Citations</h3>{row.citations.map((c,i)=><p key={i}>{c.citation}{c.locator&&' · '+c.locator}</p>)}{row.reviews?.length>0&&<details><summary>Review history</summary>{row.reviews.map((review,i)=><article className="revision" key={i}><strong>{label(review.decision)} · revision {review.revision}</strong><p>{review.reason}</p><small>{review.createdAt}</small></article>)}</details>}</>;
}

function ReviewForm({row,refresh,client,expanded}) {
    const [inspect,setInspect]=useState(expanded);
    const [decision,setDecision]=useState(''),[reason,setReason]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState(''),[observation,setObservation]=useState(null);
    const [attempt,setAttempt]=useState(0);
    useEffect(()=>{
        if (!inspect) return;
        const controller=new AbortController();
        const {signal}=controller;
        setError('');
        client.observation(row.observationId,signal).then(result=>{
            if (!signal.aborted) setObservation(result);
        }).catch(e=>{if(!signal.aborted)setError(e.message);});
        return ()=>controller.abort();
    },[client,row.observationId,attempt,inspect]);
    async function save(event) {
        event.preventDefault();
        if (!observation || !decision || !reason.trim()) return;
        setBusy(true);
        setError('');
        try {
            await client.review(row.id,{expectedVersion:row.version,decision,reason:reason.trim()});
            refresh();
        } catch(e) { setError(e.message); }
        finally { setBusy(false); }
    }
    if (!inspect) return <div><Summary row={row}/><button onClick={()=>setInspect(true)}>Inspect published source</button></div>;
    return <>
        <div><Summary row={row}/>
            {observation && <form className="portal-form" onSubmit={save}>
                <label>Decision<select required value={decision} onChange={e=>setDecision(e.target.value)}>
                    <option value="">Select a decision</option>
                    {['ACCEPTED','REJECTED','CHANGES_REQUESTED','DISPUTED'].map(d=><option key={d} value={d}>{label(d)}</option>)}
                </select></label>
                <label>Reasoning<textarea required maxLength={8000} value={reason} onChange={e=>setReason(e.target.value)}/></label>
                <button className="portal-primary" disabled={busy || !reason.trim() || !decision}>Record review</button>
            </form>}
            {error && <p className="error" role="alert">{error}</p>}
        </div>
        <section className="pg-review-source">
            {observation ? <ObservationEvidence observation={observation} client={client}/> :
                error ? <button onClick={()=>setAttempt(n=>n+1)}>Retry source</button> : <p role="status">Loading source…</p>}
        </section>
    </>;
}

function OwnActions({row,refresh,client}) {
    const [editing,setEditing]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');
    const editable=['DRAFT','CHANGES_REQUESTED'].includes(row.state),withdrawable=['DRAFT','CHANGES_REQUESTED','SUBMITTED'].includes(row.state);
    async function action(fn){setBusy(true);setError('');try{await fn();refresh();}catch(e){setError(e.message);}finally{setBusy(false);}}
    return <>{editing?<DraftForm draftKey={'revision:'+row.id+':'+row.version} initial={row} fixedField={row.field} buttonLabel="Save revision" onCancel={()=>setEditing(false)} onSave={async(_,draft)=>{await client.revise(row.id,{expectedVersion:row.version,draft});setEditing(false);refresh();}}/>:<div className="portal-actions">{editable&&<button disabled={busy} onClick={()=>setEditing(true)}>Edit draft</button>}{row.state==='DRAFT'&&<button className="portal-primary" disabled={busy} onClick={()=>action(()=>client.submit(row.id,row.version))}>Submit for review</button>}{withdrawable&&<button disabled={busy} onClick={()=>{if(window.confirm('Withdraw this contribution? Its evidence history will be retained.'))action(()=>client.withdraw(row.id,row.version));}}>Withdraw</button>}</div>}{error&&<p className="error" role="alert">{error}</p>}</>;
}

export default function ContributionPages({review=false,client=api}) {
    const [rows,setRows]=useState([]),[next,setNext]=useState(null),[generation,setGeneration]=useState(0),[busy,setBusy]=useState(true),[error,setError]=useState('');
    const load=review?client.pending:client.mine;
    function refresh(){setGeneration(old=>old+1);}
    useEffect(()=>{const controller=new AbortController();setBusy(true);setRows([]);setError('');load(0,controller.signal).then(page=>{if(!controller.signal.aborted){setRows(page.contributions);setNext(page.nextAfterId);}}).catch(e=>{if(!controller.signal.aborted)setError(e.message);}).finally(()=>{if(!controller.signal.aborted)setBusy(false);});return()=>controller.abort();},[generation,review]);
    async function more(){if(busy||!next)return;setBusy(true);try{const page=await load(next);setRows(old=>[...old,...page.contributions]);setNext(page.nextAfterId);}catch(e){setError(e.message);}finally{setBusy(false);}}
    return <><div className="row spread"><h2>{review?'Independent review queue':'My contributions'}</h2><button disabled={busy} onClick={refresh}>Refresh</button></div><p>{review?'Assess the supporting evidence before making a decision. Your own submissions are excluded.':'Track drafts, revisions and reviewer decisions. Accepted assertions are not automatically canonical metadata.'}</p>{error&&<p role="alert" className="error">{error}</p>}{busy&&<p role="status">Loading…</p>}<div className="portal-list">{rows.map((row,index)=><section className={'portal-contribution'+(review?' pg-review':'')} key={row.id+':'+row.version}>{review?<ReviewForm row={row} refresh={refresh} client={client} expanded={index===0}/>:<><Summary row={row}/><OwnActions row={row} refresh={refresh} client={client}/></>}</section>)}</div>{!busy&&!rows.length&&<p>No contributions to display.</p>}{next&&<button disabled={busy} onClick={more}>Load more</button>}</>;
}
