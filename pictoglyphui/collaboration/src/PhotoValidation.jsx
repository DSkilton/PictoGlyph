import React,{useEffect,useMemo,useRef,useState} from 'react';
import {Download, FileUp, ScanLine} from 'lucide-react';
import {checkedResults, decodeSample, maxFileBytes, openPack, runComparison} from './photoValidation.js';
import './photoValidation.css';

function save(report) {
    const file=new Blob([JSON.stringify(checkedResults(report),null,2)],{type:'application/json'});
    const link=document.createElement('a');
    link.href=URL.createObjectURL(file);
    link.download='PictoGlyph-validation-check.json';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),2000);
}

function Sample({row}) {
    const ref=useRef(null);
    useEffect(()=>{
        let active=true;
        decodeSample(row).then(image=>{
            if (active && ref.current) {
                const canvas=ref.current, ratio=canvas.width/Math.max(image.width,image.height);
                const width=ratio*image.width, height=ratio*image.height;
                canvas.getContext('2d').drawImage(image,(canvas.width-width)/2,(canvas.height-height)/2,width,height);
            }
            image.close();
        }).catch(()=>{});
        return ()=>{active=false;};
    },[row]);
    return <canvas ref={ref} width="112" height="112" aria-label="Manuscript sample"/>;
}

function Ranking({name,result}) {
    const position=result.error?'Error':result.rank===null?'Unlabelled':result.rank===0?'Outside top three':'Rank '+result.rank;
    return <div><small>{name}</small>
        <b className={result.rank===1?'pv-hit':'pv-miss'}>{position}</b>
        {result.candidates?.map(({label,score},i)=><span key={label}>{i+1}. {label} · {score.toFixed(3)}</span>)}
    </div>;
}

function Results({report,pack,trySample,origin,model,disabled}) {
    const priority=row=>row.fit.error||row.centre.error?0:row.fit.rank!==1||row.centre.rank!==1?1:2;
    const count=report.attempted;
    return <>
        <section>
            <div className="row spread"><h3>{origin}</h3>
                <button onClick={()=>save(report)}><Download size={16}/>Save results</button>
            </div>
            <p>Hiragana · {report.classes} classes · {report.version}</p>
            {report.renderer==='pillow' && <p>These fixed manuscript crops were prepared on the research PC with Pillow. Browser resizing and JPEG encoding can give different rankings.</p>}
            {report.renderer==='browser' && <p>The browser prepared both crops as 384 × 384 JPEGs.</p>}
            {model && model.version!==report.version && <p className="pv-note">This result uses a different model version from the connected service.</p>}
            <table aria-label="First choice and shortlist matches by crop">
                <thead><tr><th>Crop</th><th>First choice</th><th>In top three</th><th>Errors</th></tr></thead>
                <tbody>{[['Fit sign',report.fit],['Centre',report.centre]].map(([name,data])=>
                    <tr key={name}><th scope="row">{name}</th><td>{data.first} / {count}</td><td>{data.topThree} / {count}</td><td>{data.errors}</td></tr>)}</tbody>
            </table>
            {report.paired?<p><b>The first choice changed for {report.changedFirstChoice} of {report.paired} comparable pairs.</b> The correct label appeared in the top three with Fit sign alone for {report.fitOnlyTopThree} and with Centre alone for {report.centreOnlyTopThree}.</p>:
                <p>No pair had two successful predictions and a known label.</p>}
            <small>Each total includes errors and {report.fit.unlabelled} unlabelled records. Only complete labelled pairs count towards the comparison. These samples cannot estimate accuracy on phone photos.</small>
        </section>
        <section>
            <h3>Inspect the predictions</h3>
            <p>Errors and misses appear first. Model scores rank the candidates and can be high for a wrong answer.</p>
            {report.items.slice().sort((a,b)=>priority(a)-priority(b)).map(row=>
                <article className="pv-item" key={row.key}>
                    <div><small>#{row.index+1} · Expected</small><strong>{row.label||'Unknown'}</strong>
                        {pack && <><Sample row={pack.samples[row.index]}/><button disabled={disabled} onClick={()=>trySample(row.index)}>Inspect crop</button></>}
                    </div>
                    <Ranking name="Fit sign" result={row.fit}/><Ranking name="Centre" result={row.centre}/>
                </article>)}
        </section>
    </>;
}

export default function PhotoValidation({model,service,state,setState,trySample,hosted}) {
    const [consent,confirm]=useState(false);
    const [error,fail]=useState('');
    const [busy,setBusy]=useState('');
    const [progress,setProgress]=useState(0);
    const request=useRef(null);
    const saved=useMemo(()=>{
        if (!hosted) return null;
        try { return checkedResults(hosted); } catch {return false;}
    },[hosted]);
    const pack=service ? state.pack : undefined;
    const count=pack?.samples.length;
    const available=!!service && !!model && (!pack || pack.version===model.version);
    const report=state.report || (!pack && saved);
    const origin=state.report?(pack?'Check complete':'Imported comparison'):'Published comparison';
    function cancel() {
        request.current?.abort();
        request.current=null;
        setBusy('');
        confirm(false);
    }
    useEffect(()=>{
        cancel();
        return ()=>request.current?.abort();
    },[model?.version,available]);

    async function perform(kind,action) {
        if(request.current)return;
        const controller=new AbortController();
        request.current=controller;
        confirm(false);setBusy(kind);fail('');setProgress(0);
        try {
            const next=await action(controller.signal);
            if(!controller.signal.aborted)setState(next);
        } catch (err) {
            if(!controller.signal.aborted)fail(err instanceof SyntaxError?'Choose a valid JSON file.':err.message||'Could not complete this check.');
        } finally {
            if(request.current===controller)cancel();
        }
    }
    function open(event) {
        const file=event.target.files?.[0];
        event.target.value='';
        if(!file)return;
        perform('read',async signal=>{
            if(file.size>maxFileBytes)throw new Error('Choose a JSON file up to 12 MiB.');
            const data=JSON.parse(await file.text());
            if(data?.format==='pictoglyph-validation-v1'){
                if(!service)throw new Error('Open a results file here. Sign in to use a manuscript pack.');
                return {pack:await openPack(data,model,signal)};
            }
            return {report:checkedResults(data)};
        });
    }
    function run() {
        if(!consent||!available||!pack)return;
        perform('check',async signal=>({pack,report:await runComparison(pack,model,service,signal,setProgress)}));
    }
    return <div className="photo-validation">
        <section>
            <h3>Does the crop change the answer?</h3>
            <p>Fit sign keeps the entire sign with white margins. Centre uses a square crop that may cut off strokes.</p>
            <div className="pv-open">
                <div><b>{pack?count+' manuscript '+(count===1?'sample':'samples')+' · '+pack.version:'Open a Photo Lab comparison'}</b>
                    <small>{service?'Choose a results JSON or a private validation pack from your research PC. Opening a file stays local.':'Choose a saved results JSON to view the scores locally. Sign in to run a new check.'}</small>
                </div>
                <label><FileUp size={17}/>Open validation file<input aria-label="Open validation file" type="file" accept=".json,application/json" disabled={!!busy} onChange={open}/></label>
            </div>
            {(pack||state.report)&&<div className="row spread">
                {pack&&<button disabled={!!busy||!available} onClick={()=>trySample(0)}>Try a manuscript</button>}
                <button disabled={!!busy} className="pg-link" onClick={()=>{setState({});confirm(false);fail('');}}>Clear local file</button>
            </div>}
            {pack&&available&&<>
                <label className="pv-note"><input type="checkbox" checked={consent} disabled={!!busy} onChange={e=>confirm(e.target.checked)}/>
                    <span>I have permission to send {count*2} JPEG crops to the research server for this comparison. Labels and original files stay in this browser.</span>
                </label>
                <div className="row spread">
                    {busy==='check'?<button onClick={cancel}>Cancel check</button>:
                        <button className="portal-primary" disabled={!consent||!!busy} onClick={run}><ScanLine size={17}/>Check {count} {count===1?'image':'images'}</button>}
                    <small>Allow about {Math.ceil(count*4.2/60)} {count*4.2>60?'minutes':'minute'}. Leaving this tab stops the check.</small>
                </div>
            </>}
            {pack&&!available&&<p className="pv-note">Reconnect the model version in this pack to run the comparison.</p>}
            {busy==='check'&&<><progress value={progress} max={count*2} aria-label="Crops checked"/><span role="status">{progress} of {count*2} crops checked</span></>}
            {busy==='read'&&<p role="status">Checking the local file…</p>}
            {error&&<p className="error" role="alert">{error}</p>}
            {!pack&&!state.report&&saved===false&&<p className="error">The published comparison could not be verified.</p>}
        </section>
        {report&&<Results {...{report,pack,trySample,origin,model}} disabled={!!busy||!available}/>}
    </div>;
}
