import React,{useEffect,useLayoutEffect,useRef,useState} from 'react';
import {ArrowLeft,BookOpen,Camera,Check,ChevronRight,Images,RotateCw,ScanSearch,Trash2} from 'lucide-react';
import {sampleRecords} from './sampleRecords.js';
import {descriptor,drawCrop,jpegCrop,rankShapes,referenceImage,validatePrediction} from './imageMatcher.js';
import './photo.css';

const defaults={x:0,y:0,turn:0,zoom:100};

function CameraPicker({onFile,busy}) {
    return <div className="photo-picker">
        {['Take a photo','Choose an image'].map((label,i) => <label key={label}>
            {i?<Images size={18}/>:<Camera size={18}/>}{label}
            <input aria-label={label} type="file" accept="image/jpeg,image/png,image/webp" capture={i?undefined:'environment'}
                disabled={busy} onChange={e=>{const file=e.target.files?.[0];e.target.value='';if(file)onFile(file);}}/>
        </label>)}
    </div>;
}

function ResultList({result,src,onOpen,reset,go}) {
    const [selected,select] = useState(0);
    const {model,items} = result;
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
        <div className="photo-results">
            {items.map(({record,label,score},i) => <button key={i} aria-pressed={i===selected} onClick={()=>select(i)}>
                <b>{i+1}</b>{record && <img src={src(record)} alt=""/>}
                <span>{record?record.title:label}<small>{record?record.scriptName:model.script}</small></span>
                <strong>{score.toFixed(3)}</strong><ChevronRight size={16}/>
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

export default function Photo({service,onOpen,go,sampleImage}) {
    const [image,setImage]=useState(null);
    const [example,setExample]=useState(false);
    const [result,setResult]=useState(null);
    const [crop,setCrop]=useState(defaults);
    const [busy,setBusy]=useState(false);
    const [error,setError]=useState('');
    const [model,setModel]=useState(null);
    const [send,setSend]=useState(false);
    const [consent,setConsent]=useState(false);
    const [offline,setOffline]=useState(false);
    const canvas=useRef(null);
    const panel=useRef(null);
    const gallery=useRef(null);
    const request=useRef(null);
    const src=record=>sampleImage?sampleImage(record.id):'/assets/signs/'+record.symbolCode.toLowerCase()+'.svg';

    useEffect(()=>{
        const controller=new AbortController();
        if(service)service.recogniser(controller.signal).then(data=>{
            if (!controller.signal.aborted && data?.ready && data.script==='Hiragana' && data.model==='GlyphCNN' && typeof data.version==='string' && Number.isInteger(data.classes)) setModel(data);
        }).catch(()=>{if(!controller.signal.aborted)setOffline(true);});
        return ()=>{controller.abort();request.current?.abort();};
    },[service]);
    useEffect(()=>()=>image?.close?.(),[image]);
    useEffect(()=>{
        if (result || error) panel.current?.focus({preventScroll:true});
        if (result && window.matchMedia('(max-width:800px)').matches) panel.current?.scrollIntoView({block:'start'});
    },[result,error]);
    useLayoutEffect(()=>{if(image)drawCrop(canvas.current,image,crop);},[image,crop]);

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
        setExample(false);
        setSend(false);
        change(defaults);
    }
    async function choose(file,record) {
        setBusy(true);
        setError('');
        const controller=new AbortController();
        request.current=controller;
        try {
            if (file && (!['image/png','image/jpeg','image/webp'].includes(file.type) || file.size>20*1024*1024))
                throw new Error('Choose a JPEG, PNG or WebP file up to 20 MB.');
            const decoded=record ? await referenceImage(src(record)) : await createImageBitmap(file,{imageOrientation:'from-image'});
            if (controller.signal.aborted) { decoded.close?.(); return; }
            if (decoded.width*decoded.height>50000000 || Math.min(decoded.width,decoded.height)<32) {
                decoded.close?.();
                throw new Error('Choose a photo between 32 pixels per side and 50 megapixels.');
            }
            setImage(decoded);
            setExample(Boolean(record));
            change(defaults);
        } catch(e) {
            if(!controller.signal.aborted)setError(e.name==='Error'?e.message:'This image could not be opened. Try a JPEG or PNG.');
        } finally {if(!controller.signal.aborted)setBusy(false);}
    }

    async function analyse() {
        setError('');
        setBusy(true);
        const controller=new AbortController();
        request.current=controller;
        try {
            let items;
            if (send) {
                if (!model || !service || !consent || example) throw new Error('Please confirm the crop first.');
                const cropFile=await jpegCrop(canvas.current);
                const data=await service.recognise(cropFile,controller.signal);
                items=validatePrediction(model,data);
            } else {
                const query=descriptor(canvas.current);
                if (!gallery.current) gallery.current=await Promise.all(sampleRecords.map(async record => ({
                    record,vector:descriptor(await referenceImage(src(record)))
                })));
                items=rankShapes(query,gallery.current);
            }
            if (!controller.signal.aborted) setResult({items,model:send?model:null});
        } catch(e) {
            if (!controller.signal.aborted) setError(e.status===422?'The model needs a clearer image. Check the light and crop.':e.message);
        } finally {
            if(!controller.signal.aborted){setBusy(false);setConsent(false);}
        }
    }

    return <div className="photo-page">
        <div className="pg-heading"><div><h2>{image?'Check your sign':'Photograph a sign'}</h2>
            <p>{image?'Review one symbol at a time. You can discard the image at any point.':'Use a clear, evenly lit image and include a small margin around the sign.'}</p>
        </div>{image && <button onClick={discard}><Trash2 size={17}/>Discard image</button>}</div>
        <div className="photo-layout">
            {!image ? <>
                <section className="photo-start">
                    <div className="photo-guide"><img alt="Illustrated eye inside the frame" src={src(sampleRecords[3])}/></div>
                    <h3>Frame one sign</h3>
                    <CameraPicker busy={busy} onFile={file=>choose(file)}/>
                    <small>Only photograph material you have permission to use. If camera access is unavailable, choose a saved image.</small>
                </section>
                <section><h3>Try an illustration</h3>
                    <p>These examples come from the fictional catalogue. Try one to see how the local comparison works.</p>
                    <div className="photo-examples">{sampleRecords.slice(0,4).map(record=><button key={record.id} disabled={busy} onClick={()=>choose(null,record)}>
                        <img alt="" src={src(record)}/>{record.title}
                    </button>)}</div>
                    <h3>What can I test?</h3>
                    <p><b>Local shape comparison</b> ranks 24 illustrated signs across four scripts. It works best with dark, isolated marks against a plain background. Your image stays on this device.</p>
                    <p className="photo-notice">{model?'The Hiragana research model is also connected. Only a crop you confirm will be sent.':
                        'The trained Hiragana model is '+(offline?'temporarily unavailable.':'not connected here.')+' The local comparison is a separate baseline.'}</p>
                </section>
            </> : <>
                <section className="photo-edit">
                    <canvas ref={canvas} width="384" height="384" aria-label="Preview of the selected square crop"/>
                    {!result && <fieldset disabled={busy}>
                        {['zoom','x','y'].map((name,i)=><label key={name}>{['Zoom','Horizontal','Vertical'][i]}
                            <input type="range" min={i?-100:50} max={i?100:500} value={crop[name]} onChange={e=>change({...crop,[name]:+e.target.value})}/>
                        </label>)}
                        <div className="row"><button onClick={()=>change({...crop,turn:(crop.turn+1)%4})}><RotateCw size={16}/>Rotate</button><button onClick={()=>change(defaults)}>Reset crop</button></div>
                    </fieldset>}
                    {result && <button onClick={()=>change(crop)}>Edit crop</button>}
                </section>
                <section className="photo-action" ref={panel} tabIndex={-1} aria-label="Image comparison">
                    {result ? <ResultList {...{result,src,onOpen,go}} reset={()=>change(crop)}/> : <>
                        <div className="photo-tag">{example?'Sample illustration':'Your image'}</div>
                        <h3>Choose the comparison</h3>
                        <button className="photo-method" aria-pressed={!send} disabled={busy} onClick={()=>{setSend(false);change(crop);}}>
                            <span>Local shape comparison<small>Egyptian, Linear B, cuneiform and Phoenician illustrations. No upload.</small></span>{!send&&<Check size={19}/>}
                        </button>
                        {model && !example && <button className="photo-method" aria-pressed={send} disabled={busy} onClick={()=>{setSend(true);change(crop);}}>
                            <span>Hiragana · {model.model}<small>{model.classes} classes · {model.version} · Research server</small></span>{send&&<Check size={19}/>}
                        </button>}
                        {send ? <label className="photo-consent"><input type="checkbox" checked={consent} disabled={busy} onChange={e=>setConsent(e.target.checked)}/>
                            I have permission to send this 384 × 384 crop to the PictoGlyph server for Hiragana classification. The original image and its metadata stay here.</label> :
                            <p>We compare the shape of the mark with the reference tiles. A similar shape cannot establish meaning, date or origin.</p>}
                        <button className="portal-primary" disabled={busy || (send&&!consent)} onClick={analyse}><ScanSearch size={18}/>{busy?'Comparing…':send?'Send crop for analysis':'Compare on this device'}</button>
                    </>}
                    {error && <p className="error" role="alert">{error}</p>}
                </section>
            </>}
        </div>
        {!image && error && <p className="error" role="alert">{error}</p>}
    </div>;
}
