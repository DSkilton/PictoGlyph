import React from 'react';
import {ArrowRight, BookMarked, Camera, ChevronRight, Search, TriangleAlert} from 'lucide-react';
import {archiveIndex, matchesFinding, outcomes} from './findingsModel.js';

export function ArchiveIndex({pack,open,search,setSearch,filter,setFilter,topic,setTopic}) {
    const rows = archiveIndex(pack);
    const visible = rows.filter(row => (topic==='all' || row.category===topic) && matchesFinding(row,search));
    const filtered = visible.filter(row => filter==='all' || row.status===filter);
    const clear = () => { setSearch(''); setFilter('all'); setTopic('all'); };
    return <>
        <div className="rf-tools">
            <label><Search size={18}/><input type="search" value={search} onChange={e => setSearch(e.target.value)}
                aria-label="Search findings" placeholder="Search a script, experiment or object"/></label>
            <select aria-label="Research topic" value={topic} onChange={e => setTopic(e.target.value)}>
                <option value="all">All topics</option>
                {[...new Set(rows.map(row=>row.category))].sort().map(name => <option key={name}>{name}</option>)}
            </select>
            <button onClick={clear}>Reset filters</button>
        </div>
        <div className="rf-outcomes" role="group" aria-label="Filter by outcome">
            {Object.entries({all:'All findings',...outcomes}).map(([key,title]) =>
                <button aria-pressed={filter===key} key={key} onClick={() => setFilter(key)}>
                    <b>{key==='all'?visible.length:visible.filter(row => row.status===key).length}</b>{title}
                </button>)}
        </div>
        <p className="rf-guide" role="status">{filtered.length} of {rows.length} entries. {filter==='blocked' ?
            'These studies lacked eligible evidence, permission or a valid control.' : 'Outcomes describe a comparison or observation. Related studies can reuse the same objects.'}</p>
        {filtered.length>0 ? <section className="rf-list rf-archive" aria-label="Findings by topic">
            {filtered.map(row => <button key={row.id} onClick={() => open(row.id)}>
                <span className="rf-summary">
                    <span className="rf-phases">{row.category} · {row.phase}</span>
                    <strong>{row.title}</strong>
                    <span>{row.summary}</span>
                </span>
                <span className="rf-status" data-outcome={row.status}>{outcomes[row.status]}</span><ChevronRight size={18}/>
            </button>)}
        </section> : <section><h3>No matching findings</h3><p>Try another topic or select all outcomes.</p><button onClick={clear}>Clear filters</button></section>}
    </>;
}

export function FindingPage({row,pack,open,tryPhoto}) {
    const related = pack.archive.filter(r => r.id!==row.id && r.category===row.category).slice(0,3);
    return <>
        <div className="rf-eyebrow">{row.category} · {row.phase}</div>
        <h2>{row.title}</h2><p className="rf-lede">{row.summary}</p>
        <div className="rf-case">
            <section>
                <span className="rf-status" data-outcome={row.status}>{outcomes[row.status]}</span>
                <h3 className="rf-subhead">How we tested it</h3><p>{row.method}</p>
                <div className="rf-caveat"><TriangleAlert size={18}/><span><b>Limits and alternative explanations</b>{row.limitation}</span></div>
                {tryPhoto && row.export?.format==='pictoglyph-glyphcnn-rgb64-v1' && <button className="portal-primary" onClick={tryPhoto}><Camera size={17}/>Open Photo Lab</button>}
                <div className="rf-reference"><BookMarked size={17}/><span>{row.source}</span></div>
            </section>
            <div>
                {row.metrics.length>0 && <section className="rf-summary-data"><h3>Reported results</h3>
                    {row.metrics.map((metric,index) => <div className="row spread" key={index}><span>{metric.label}</span><strong>{metric.value}</strong></div>)}
                </section>}
                {!!related.length && <section className="rf-related"><h3>Related findings</h3>
                    {related.map(item => <button key={item.id} onClick={()=>open(item.id)}>{item.title}<ArrowRight size={17}/></button>)}
                </section>}
            </div>
        </div>
    </>;
}
