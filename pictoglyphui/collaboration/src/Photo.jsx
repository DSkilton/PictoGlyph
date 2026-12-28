import React,{useEffect,useLayoutEffect,useRef,useState} from 'react';
import {ArrowLeft,BookOpen,Camera,Check,ChevronRight,Images,Expand,Focus,ClipboardList,ScanLine,RotateCw,ScanSearch,Trash2} from 'lucide-react';
import {sampleRecords} from './sampleRecords.js';
import {centreCrop,fitImage,descriptor,drawCrop,jpegCrop,rankShapes,referenceImage,validatePrediction} from './imageMatcher.js';
import {availableModel,linkedStudy,photoAttempt,attemptOutcome} from './photoSession.js';
import {validateFindings} from './findingsModel.js';
import PhotoValidation from './PhotoValidation.jsx';
import {decodeSample} from './photoValidation.js';
import PhotoLog from './PhotoLog.jsx';
import './photo.css';

const views=[['identify','Identify',Camera],['validation','Validation',ScanLine],['log','Photo log',ClipboardList]];

function CameraPicker({onFile,busy}) {
    return <div className="photo-picker">
        {['Take a photo','Choose an image'].map((label,i) => <label key={label}>
            {i?<Images size={18}/>:<Camera size={18}/>}{label}
            <input aria-label={label} type="file" accept="image/jpeg,image/png,image/webp" capture={i?undefined:'environment'}
                disabled={busy} onChange={e=>{const file=e.target.files?.[0];e.target.value='';if(file)onFile(file,i?'Gallery':'Camera');}}/>
        </label>)}
    </div>;
}

function ResultList({result,src,onOpen,reset,go}) {
    const [selected,select] = useState(0);
    const {model,items,attempt} = result;
    if (!items.length) return <>
        <h3>No reliable match</h3>
        <p>The shape was too different from the illustrated references. Try a closer crop, improve contrast or leave it unidentified.</p>
        <button onClick={reset}>Adjust crop</button><button onClick={()=>go('catalogue')}>Browse catalogue</button>
    </>;
    const current=items[selected];
    return <>
        <div className="photo-tag">{model?'Hiragana · '+model.model+' · '+model.version:'Local shape comparison · 24 references'}</div>
        <h3>Possible matches</h3>
        <p>{model ? 'The model ranks known Hiragana classes, even for an unfamiliar image. Scores are uncalibrated.' :
            'These are the closest illustrated shapes. Similarity ranges from 0 to 1 and does not measure probability.'}</p>
        {attempt?.expected && <div className="photo-truth" data-match={attempt.rank===1}>Expected <b>{attempt.expected}</b> · {attemptOutcome(attempt)}</div>}
        <div className="photo-results">
            {items.map(({record,label,score},i) => <button key={i} aria-pressed={i===selected} onClick={()=>select(i)}>
                <b>{i+1}</b>{record && <img src={src(record)} alt=""/>}
                <span>{record?record.title:label}<small>{record?record.scriptName:model.script}</small></span>
                {model && <meter min="0" max="1" value={score} aria-label={'Model score for '+label}/>}<strong>{score.toFixed(3)}</strong><ChevronRight size={16}/>
            </button>)}
        </div>
        {current.record ? <>
            <div className="photo-reference"><img src={src(current.record)} alt={current.record.title}/>
                <div><b>{current.record.symbolCode} · {current.record.title}</b><p>Compare orientation, outline and interior strokes with your crop.</p></div>
            </div>
            {onOpen && <button onClick={()=>onOpen(current.record)}><BookOpen size={16}/>Open sample record</button>}
        </> : <p><b>Candidate {selected+1} · {current.label}</b><br/>This is a visual classification. Check the surrounding writing before interpreting it.</p>}
        <button className="pg-link" onClick={reset}><ArrowLeft size={16}/>None fit · Adjust crop</button>
    </>;
}

function ResearchEvidence({study,go}) {
    if (!study) return null;
    return <aside className="photo-study">
        <div><small>Manuscript validation · Matching export</small>
            <h3>{study.title}</h3><p>{study.summary}</p>
            <strong>These scores do not measure accuracy on phone photos.</strong>
        </div>
        <button onClick={()=>go('findings',study.id)}><BookOpen size={16}/>See the evidence</button>
    </aside>;
}

function ExpectedSign({model,value,change}) {
    return <label className="photo-known">Expected sign, if known
        {model.labels ? <select value={value} onChange={e=>change(e.target.value)}>
            <option value="">Unknown or outside Hiragana</option>
            {model.labels.map(label=><option key={label} value={label}>{label}</option>)}
        </select> : <input maxLength={96} placeholder="Optional exact label" value={value} onChange={e=>change(e.target.value)}/>}
        <small>Set before analysis. This label stays in your tab and the optional log.</small>
    </label>;
}

export default function Photo({service,onOpen,go,sampleImage,report,setReport,validation,setValidation,attempts,setAttempts}) {
    const [view,setView]=useState('identify');
    const [image,setImage]=useState(null);
    const [source,setSource]=useState('');
    const [sample,setSample]=useState(null);
    const [expected,setExpected]=useState('');
    const [result,setResult]=useState(null);
    const [crop,setCrop]=useState(centreCrop);
    const [busy,setBusy]=useState(false);
    const [error,setError]=useState('');
    const [model,setModel]=useState(null);
    const [send,setSend]=useState(false);
    const [consent,setConsent]=useState(false);
    const [status,setStatus]=useState(service?'Checking the research model…':'Sample workspace · Local only');
    const canvas=useRef(null);
    const panel=useRef(null);
    const gallery=useRef(null);
    const request=useRef(null);
    const src=record=>sampleImage?sampleImage(record.id):'/assets/signs/'+record.symbolCode.toLowerCase()+'.svg';
    const example=source==='Illustration';
    const manuscript=sample!==null;
    const pack=validation.pack;
    const compatible=!!pack && !!model && pack.version===model.version;
    const study=linkedStudy(report,model);

    useEffect(()=>{
        if(!service)return;
        const controller=new AbortController();
        const {signal}=controller;
        service.recogniser(signal).then(data=>{
            if(signal.aborted)return;
            const ready=availableModel(data);
            setModel(ready);
            setStatus(ready?'Hiragana · '+ready.classes+' classes':'Model offline · Local comparison available');
        }).catch(()=>{if(!signal.aborted)setStatus('Model unavailable · Local comparison available');});
        return ()=>controller.abort();
    },[service]);
    useEffect(()=>{
        if (!service || report!==undefined) return;
        const controller=new AbortController();
        service.findings(controller.signal).then(data=>{
            if(!controller.signal.aborted)setReport(data ? validateFindings(data) : null);
        }).catch(()=>{});
        return ()=>controller.abort();
    },[service,report,setReport]);
    useEffect(()=>()=>request.current?.abort(),[]);
    useEffect(()=>()=>image?.close?.(),[image]);
    useEffect(()=>{
        if (result || error) panel.current?.focus({preventScroll:true});
        if (result && window.matchMedia('(max-width:800px)').matches) panel.current?.scrollIntoView({block:'start'});
    },[result,error]);
    useLayoutEffect(()=>{if(image && view==='identify')drawCrop(canvas.current,image,crop);},[image,crop,view]);

    function change(next) {
        setResult(null);
        setConsent(false);
        setCrop(next);
        setError('');
    }
    function discard() {
        request.current?.abort();
        setBusy(false);
        setImage(null);
        setSource('');
        setSample(null);
        setExpected('');
        setSend(false);
        change(centreCrop);
    }
    function switchView(next) {
        if (view===next) return;
        setConsent(false);
        if(manuscript)discard();
        setView(next);
        window.scrollTo(0,0);
    }
    async function choose(load,kind,index=null) {
        request.current?.abort();
        setBusy(true);
        setError('');
        setConsent(false);
        const controller=new AbortController();
        request.current=controller;
        try {
            const decoded=await load();
            if (controller.signal.aborted) { decoded.close?.(); return; }
            if (decoded.width*decoded.height>50000000 || (index===null && Math.min(decoded.width,decoded.height)<32)) {
                decoded.close?.();
                throw new Error('Choose a photo between 32 pixels per side and 50 megapixels.');
            }
            setImage(decoded);
            setSource(kind);
            setSample(index);
            setExpected(index===null?'':pack.samples[index].label);
            setSend(index!==null);
            change(index===null?centreCrop:fitImage(decoded));
            setView('identify');
            window.scrollTo(0,0);
        } catch(e) {
            if(!controller.signal.aborted)setError(e.name==='Error'?e.message:'This image could not be opened. Try a JPEG or PNG.');
        } finally {if(!controller.signal.aborted)setBusy(false);}
    }
    function chooseFile(file,kind) {
        if(!['image/png','image/jpeg','image/webp'].includes(file.type) || file.size>20*1024*1024){
            setError('Choose a JPEG, PNG or WebP file up to 20 MB.');
            return;
        }
        return choose(()=>createImageBitmap(file,{imageOrientation:'from-image'}),kind);
    }
    function trySample(index){
        if (!compatible || !pack.samples[index] || busy) return;
        return choose(()=>decodeSample(pack.samples[index]),'Validation',index);
    }
    async function analyse() {
        setError('');
        setBusy(true);
        const controller=new AbortController();
        request.current=controller;
        const record=(items,message)=>{
            const attempt=photoAttempt(model,source,expected.trim(),crop,items,message);
            if(!manuscript)setAttempts(previous=>[...previous,attempt]);
            return attempt;
        };
        try {
            let items;
            if (send) {
                if (!model || !service || !consent || example) throw new Error('Please confirm the crop first.');
                const cropFile=await jpegCrop(canvas.current);
                if (controller.signal.aborted)return;
                const data=await service.recognise(cropFile,controller.signal);
                items=validatePrediction(model,data);
            } else {
                const query=descriptor(canvas.current);
                if (!gallery.current) gallery.current=await Promise.all(sampleRecords.map(async record => ({
                    record,vector:descriptor(await referenceImage(src(record)))
                })));
                items=rankShapes(query,gallery.current);
            }
            if (!controller.signal.aborted) setResult({items,model:send?model:null,attempt:send?record(items):null});
        } catch(e) {
            if(!controller.signal.aborted){
                const message=e.status===422?'The model needs a clearer image. Check the light and crop.':e.message;
                setError(message);
                if (send)record(null,message);
            }
        } finally {
            if(!controller.signal.aborted){setBusy(false);setConsent(false);}
        }
    }

    return <div className="photo-page">
        <div className="photo-bar">
            <nav aria-label="Photo Lab">{views.filter(([key])=>service||key!=='log').map(([key,label,Icon])=>
                <button key={key} disabled={busy} aria-current={view===key?'page':undefined} onClick={()=>switchView(key)}>
                    <Icon size={16}/>{label}{key==='log' && attempts.length>0?' ('+attempts.length+')':''}
                </button>)}</nav>
            <span data-online={!!model} role="status">{status}</span>
        </div>
        {view==='log' && <PhotoLog attempts={attempts} clear={()=>setAttempts([])}/>}
        {view==='validation' && <>
            <PhotoValidation {...{model,service,trySample}} state={validation} setState={setValidation} hosted={report?.photoValidation}/>
            {error && <p className="error" role="alert">{error}</p>}
        </>}
        {view==='identify' && <>
        <div className="pg-heading"><div><h2>{image?'Check your sign':'Photograph a sign'}</h2>
            <p>{image?'Review the crop before you compare. Keep the whole sign visible.':'Use a clear, evenly lit image and include a small margin around one sign.'}</p>
        </div>{image && <button onClick={discard}><Trash2 size={17}/>Discard image</button>}</div>
        <div className="photo-layout">
            {!image ? <>
                <section className="photo-start">
                    <div className="photo-guide"><img alt="Illustrated eye inside the frame" src={src(sampleRecords[3])}/></div>
                    <h3>Frame one sign</h3>
                    <CameraPicker busy={busy} onFile={chooseFile}/>
                    <small>Only photograph material you have permission to use. Choose a saved image if the camera is unavailable.</small>
                </section>
                <section>
                    {model && <div className="photo-model-intro">
                        <div className="photo-tag">GlyphCNN · {model.version}</div>
                        <h3>Identify Hiragana</h3>
                        <p>Get three suggestions for a handwritten sign. Only a crop you approve goes to the research server.</p>
                        {compatible ? <button disabled={busy} onClick={()=>trySample(0)}>Try a manuscript</button>:
                            <button onClick={()=>switchView('validation')}><ScanLine size={17}/>Check validation images</button>}
                    </div>}
                    <h3>Try an illustration</h3>
                    <p>Compare shapes with 24 fictional catalogue records on this device.</p>
                    <div className="photo-examples">{sampleRecords.slice(0,4).map(record=><button key={record.id} disabled={busy}
                        onClick={()=>choose(()=>referenceImage(src(record)),'Illustration')}>
                        <img alt="" src={src(record)}/>{record.title}
                    </button>)}</div>
                    {!model && <p className="photo-notice">The local comparison checks illustrated shapes only. It works best with dark marks against a plain background.</p>}
                </section>
            </> : <>
                <section className="photo-edit">
                    <canvas ref={canvas} width="384" height="384" aria-label="Preview of the selected square crop"/>
                    {!result && <fieldset disabled={busy}>
                        {['zoom','x','y'].map((name,i)=><label key={name}>{['Zoom','Horizontal','Vertical'][i]}
                            <input type="range" min={i?-100:Math.min(50,fitImage(image).zoom)} max={i?100:500} step="any" value={crop[name]} onChange={e=>change({...crop,[name]:+e.target.value})}/>
                        </label>)}
                        <div className="row">
                            <button onClick={()=>change({...fitImage(image),turn:crop.turn})}><Expand size={15}/>Fit sign</button>
                            <button onClick={()=>change({...centreCrop,turn:crop.turn})}><Focus size={15}/>Centre</button>
                            <button onClick={()=>change({...crop,turn:(crop.turn+1)%4})}><RotateCw size={15}/>Rotate</button>
                            <button className="pg-link" onClick={()=>change(centreCrop)}>Reset crop</button>
                        </div>
                    </fieldset>}
                    {result && <button onClick={()=>change(crop)}>Edit crop</button>}
                </section>
                <section className="photo-action" ref={panel} tabIndex={-1} aria-label="Image comparison">
                    {result ? <>
                        <ResultList {...{result,src,onOpen,go}} reset={()=>change(crop)}/>
                        {manuscript && <button disabled={busy} onClick={()=>trySample((sample+1)%pack.samples.length)}>Next sample</button>}
                    </> : <>
                        <div className="photo-tag">{example?'Sample illustration':manuscript?'Validation sample '+(sample+1):'Your image'}</div>
                        <h3>Choose the comparison</h3>
                        {model && !example && <button className="photo-method" aria-pressed={send} disabled={busy} onClick={()=>{setSend(true);change(crop);}}>
                            <span>Hiragana · {model.model}<small>{model.classes} classes · {model.version} · Research server</small></span>{send&&<Check size={19}/>}
                        </button>}
                        {!manuscript && <button className="photo-method" aria-pressed={!send} disabled={busy} onClick={()=>{setSend(false);change(crop);}}>
                            <span>Local shape comparison<small>Egyptian, Linear B, cuneiform and Phoenician illustrations. No upload.</small></span>{!send&&<Check size={19}/>}
                        </button>}
                        {send ? <>
                            {manuscript?<p>The recorded label will be revealed with your result.</p>:
                                <fieldset disabled={busy}><ExpectedSign model={model} value={expected} change={value=>{setExpected(value);setConsent(false);}}/></fieldset>}
                            <label className="photo-consent"><input type="checkbox" checked={consent} disabled={busy} onChange={e=>setConsent(e.target.checked)}/>
                                I have permission to send this 384 × 384 crop to the PictoGlyph server for Hiragana classification. The original file, metadata and label stay here.</label>
                        </>:<p>Similar shapes cannot establish meaning, date or origin.</p>}
                        <button className="portal-primary" disabled={busy || (send&&!consent)} onClick={analyse}><ScanSearch size={18}/>{busy?'Comparing…':send?'Send crop for analysis':'Compare on this device'}</button>
                    </>}
                    {error && <p className="error" role="alert">{error}</p>}
                </section>
            </>}
        </div>
        {!image && error && <p className="error" role="alert">{error}</p>}
        </>}
        <ResearchEvidence {...{study,go}}/>
    </div>;
}
