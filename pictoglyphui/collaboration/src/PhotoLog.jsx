import React,{useState} from 'react';
import {Download,Trash2} from 'lucide-react';
import {attemptOutcome,savePhotoLog} from './photoSession.js';

export default function PhotoLog({attempts,clear}) {
    const [confirming,setConfirming]=useState(false);
    const ranked=attempts.filter(row=>row.rank!==null);
    return <section className="photo-log">
        <div className="row spread">
            <h3>Photo attempts</h3>
            {!!attempts.length && <button className="portal-primary" onClick={()=>savePhotoLog(attempts)}><Download size={16}/>Save photo log</button>}
        </div>
        <p>Each camera or file submission to the model counts once, including retries. Manuscript checks and local comparisons stay separate.</p>
        <p>This log lives in this tab until you clear it, reload or sign out. The download includes predictions, expected labels, errors and crop settings. Images and filenames are excluded.</p>
        {!attempts.length ? <strong>No attempts yet. Open Identify and submit a crop to the research model.</strong> : <>
            <div className="photo-counts">
                <div><small>Attempts</small><b>{attempts.length}</b></div>
                <div><small>Labelled results</small><b>{ranked.length}</b></div>
                <div><small>In top three</small><b>{ranked.filter(row=>row.rank>0).length}</b></div>
                <div><small>Errors</small><b>{attempts.filter(row=>row.error).length}</b></div>
            </div>
            <ol>{attempts.map((row,i)=><li key={i}>
                <div><small>#{i+1} · {row.source} · {row.version}</small>
                    <strong>{row.error || row.candidates.map(candidate=>candidate.label).join(' · ')}</strong></div>
                <div><small>Expected {row.expected||'unknown'}</small><b>{attemptOutcome(row)}</b></div>
            </li>)}</ol>
            {confirming ? <div className="row">
                <button onClick={()=>{clear();setConfirming(false);}}>Clear all attempts</button>
                <button onClick={()=>setConfirming(false)}>Keep log</button>
            </div>:<button className="pg-link" onClick={()=>setConfirming(true)}><Trash2 size={16}/>Clear log</button>}
        </>}
    </section>;
}
