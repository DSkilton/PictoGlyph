import React, {useState,useEffect} from 'react';
import {ArrowLeft, ArrowRight, BookOpen, BookOpenCheck, ChevronRight, Files, FileUp, Search, TriangleAlert} from 'lucide-react';
import {comparisonText, findStudies, metricDescriptions, questions, validateFindings} from './findingsModel.js';
import KuRoStudy, {PracticeLedger} from './KuRoStudy.jsx';
import {ArchiveIndex,FindingPage} from './ResearchArchive.jsx';
import './findings.css';

function ReportPicker({setReport}) {
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    async function read(event) {
        const file = event.target.files?.[0];
        if (!file) return;
        event.target.value = '';
        setBusy(true);
        setError('');
        try {
            if (file.size > 1024*1024) throw new Error('Choose a PictoGlyph report smaller than 1 MB.');
            setReport(validateFindings(JSON.parse(await file.text())));
        } catch (e) {
            setError(e instanceof SyntaxError ? 'This is not a JSON report. Choose the PictoGlyph findings file.' : e.message);
        } finally { setBusy(false); }
    }
    return <section className="rf-picker">
        <div><h3>Open your study results</h3>
            <p>Choose the PictoGlyph findings JSON to explore the figures and tablet entries. It stays in this tab and clears on exit.</p>
            {error && <p role="alert" className="error">{error}</p>}</div>
        <label className="rf-upload"><FileUp size={17}/>{busy ? 'Opening…' : 'Open findings file'}
            <input type="file" accept=".json,application/json" onChange={read} disabled={busy} aria-label="Open findings file"/></label>
    </section>;
}

function StudyList({pack,open,search,filter,setSearch,setFilter}) {
    const list = findStudies(pack,search,filter);
    const stats = pack?.kuRoSummary;
    const featured = list[0]?.id==='P75';
    return <>
        <div className="rf-tools">
            <label><Search size={18}/><input type="search" aria-label="Search findings" placeholder="Search a script, tablet or study" value={search} onChange={e => setSearch(e.target.value)}/></label>
            {pack && <select aria-label="Study status" value={filter} onChange={e => setFilter(e.target.value)}>
                <option value="all">All studies</option><option value="complete">With results</option><option value="blocked">Blocked</option>
            </select>}
            <span role="status">{list.length} {list.length===1?'study':'studies'}</span>
        </div>
        {featured && <button className="rf-feature" onClick={() => open('P75')}>
            <span className="rf-feature-text"><span className="rf-eyebrow"><BookOpenCheck size={17}/>P75 · Linear A</span>
                <strong>{list[0].title}</strong><span>{list[0].summary}</span>
                <span className="rf-cta">{stats?'Explore the tablets':'Try a practice example'} <ArrowRight size={17}/></span>
            </span>
            {stats && <span className="rf-tally">
                <span><b>{stats.exact}</b> of {stats.checks}</span>
                <span>checks balanced</span>
                <span className="rf-checks" aria-hidden="true">{Array.from({length:stats.checks},(_,i) => <i key={i} data-exact={i<stats.exact}/>)}</span>
                <span>{pack.kuRoCases.length} gaps on {stats.tablets} tablets</span>
            </span>}
        </button>}
        {list.length > Number(featured) && <section className="rf-list" aria-label="Studies">
            {list.filter(row => row.id!=='P75').map(row => <button key={row.id} onClick={() => open(row.id)}>
                <span className="rf-code">{row.id}</span>
                <span className="rf-summary"><strong>{row.title}</strong><span>{row.summary}</span></span>
                {pack && <span className="rf-status" data-blocked={row.status==='blocked'}>{row.status==='blocked' ? 'Blocked' :
                    row.results.length+(row.results.length===1?' comparison':' comparisons')}</span>}
                <ChevronRight size={19}/>
            </button>)}
        </section>}
        {!list.length && <section><h3>No studies found</h3><p>Try a script, a study number or a shorter phrase.</p>
            <button onClick={() => { setSearch(''); setFilter('all'); }}>Clear filters</button></section>}
    </>;
}

function ScoreBar({title,score,label,baseline=false}) {
    return <div className="rf-bar">
        <span>{title}</span>
        <svg width="100%" height="13" aria-hidden="true">
            <rect width="100%" height="13" rx="3" fill="#eef1ef"/>
            <rect width={score*100+'%'} height="13" rx="3" fill={baseline?'#788f9a':'#14695f'}/>
        </svg>
        <strong>{label}</strong>
    </div>;
}

function Comparison({row}) {
    const {score,baseline,difference} = comparisonText(row);
    return <section className="rf-comparison">
        <div className="row spread"><span className="rf-eyebrow">{row.metric}</span><span className="rf-n">n = {row.n.toLocaleString('en-GB')}</span></div>
        <h3>{row.dataset}</h3><p>{metricDescriptions[row.metric]}</p>
        <ScoreBar title={row.method} score={row.score} label={score}/>
        <ScoreBar title={row.control} score={row.baseline} label={baseline} baseline/>
        <div className="rf-change">
            <b data-lower={row.gain<0}>{difference}</b>
            <span>{row.gain===0?'Equal scores':row.gain<0?'Below control':'Above control'}</span>
            {row.coverage !== undefined && <span>Coverage {(row.coverage*100).toFixed(1)}%</span>}
        </div>
    </section>;
}

function Experiment({study,report}) {
    return <>
        <div className="rf-eyebrow">{study.id} · {study.status==='blocked'?'Blocked':'Full CPU replay'}</div>
        <h2>{study.title}</h2><p className="rf-lede">{study.summary}</p>
        <div className="rf-caveat"><TriangleAlert size={18}/><span><b>{study.status==='blocked'?'Why there is no result':'What to keep in mind'}</b> {study.caveat}</span></div>
        {study.results.length>0 && <>
            <div className="rf-comparisons">
                {study.results.map(row => <Comparison key={row.dataset+row.metric} row={row}/>)}
            </div>
            <p className="rf-foot">The second bar shows the control. All bars start at zero and end at one or 100%. Changes in rates use percentage points (pp). {report.scope}</p>
        </>}
        <details className="rf-sources"><summary>Sources and study notes</summary>
            <p>{report.title} · {report.name} · {study.id}</p>
            <p>{report.status} · Checked {report.checkedOn}</p>
            <ul>{study.sources.map(source => <li key={source}>{source}</li>)}</ul><p>{report.caveat}</p>
        </details>
    </>;
}

function Method({study}) {
    if (study.id==='P75') return <PracticeLedger/>;
    return <>
        <div className="rf-eyebrow">{study.id} · Study method</div>
        <h2>{study.title}</h2>
        <p className="rf-lede">{study.summary}</p>
        <section><h3>How to read this study</h3>
            <p>Compare the method with its own control on the same examples. Check how many objects were available and whether the test reused material from earlier work.</p>
            <p>The study overview contains no measured scores. Open a findings file to inspect the actual results and sources.</p>
        </section>
    </>;
}

export default function Findings({finding,open,report:pack,setReport,load,tryPhoto}) {
    const [search,setSearch] = useState('');
    const [filter,setFilter] = useState('all');
    const [topic,setTopic] = useState('all');
    const [message,setMessage] = useState('');
    const pending = Boolean(load && pack===undefined);
    useEffect(() => {
        if (!pending) return;
        const controller = new AbortController();
        setMessage('');
        load(controller.signal).then(data => {
            if (!controller.signal.aborted) setReport(data ? validateFindings(data) : null);
        }).catch(() => {
            if (controller.signal.aborted) return;
            setMessage('The hosted findings could not be opened. Retry or choose a local report.');
            setReport(null);
        });
        return () => controller.abort();
    },[load,pending,setReport]);
    if (pending) return <p role="status">Loading the research archive…</p>;
    const study = questions.find(row => row.id===finding);
    const selected = pack?.archive?.find(row => row.id===finding);
    const list = {pack,open,search,filter,setSearch,setFilter,topic,setTopic};
    const back = <button className="pg-link rf-back" onClick={() => open(null)}><ArrowLeft size={17}/>All research findings</button>;
    return <div className="rf">
        {message && !pack && <div className="rf-caveat"><span role="alert">{message}</span><button onClick={()=>setReport(undefined)}>Retry</button></div>}
        {selected ? <>{back}<FindingPage row={selected} pack={pack} open={open} tryPhoto={tryPhoto}/></> : study ? <>
            {back}
            {!pack ? <><Method study={study}/><ReportPicker setReport={setReport}/></> :
                finding==='P75' ? <KuRoStudy pack={pack} query={search}/> : <Experiment study={pack.studies.find(row => row.id===finding)} report={pack.studyReport}/>}
        </> : <>
            <div className="pg-heading"><div>
                <h2>Research findings</h2>
                <p>{pack ? 'Follow the evidence, including negative results, mixed findings and tests that could not run.' :
                    'Explore the research questions and methods. Open a report to view its results.'}</p>
            </div>
                {pack && <button onClick={() => {setReport(null); setFilter('all'); setSearch(''); setTopic('all');}}><Files size={17}/>Close report</button>}
                {load && !pack && !message && <button onClick={()=>setReport(undefined)}>Reload hosted report</button>}
            </div>
            {!pack && <ReportPicker setReport={setReport}/>}
            {pack && <div className="rf-report"><BookOpen size={17}/>{pack.studyReport.title} · Checked {pack.studyReport.checkedOn}</div>}
            {pack?.archive ? <ArchiveIndex {...list}/> : <StudyList {...list}/>}
            {pack && <p className="rf-foot">{pack.studyReport.caveat}</p>}
        </>}
    </div>;
}
