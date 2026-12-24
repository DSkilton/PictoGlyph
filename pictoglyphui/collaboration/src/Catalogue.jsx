import React, {useEffect, useRef, useState} from 'react';
import {ArrowRight, Check, Columns2, List, LayoutGrid, Search, SlidersHorizontal, X} from 'lucide-react';
import {fields,label} from './fields.js';
import {DraftForm,ObservationImage,ObservationEvidence} from './ObservationView.jsx';
import {groupByField,matches,titleOf} from './collection.js';
import {ImageViewer} from './Compare.jsx';
import {useCollection} from './useCollection.js';

export function Loading({collection}) {
    if (collection.error) return <p role="alert" className="error">{collection.error} <button onClick={collection.retry}>Try again</button></p>;
    if (collection.loading) return <p role="status">Loading observations…</p>;
    if (collection.page?.releaseId == null) return <section><h3>No published collection yet</h3>
        <p>Your account is active. Observations will appear here when the first rights-cleared release is published.</p>
        <button onClick={collection.retry}>Check again</button></section>;
    return null;
}

function CompareButton({record,selection,toggle}) {
    const selected = selection.some(r => r.id===record.id);
    return <button className="pg-pick" aria-pressed={selected} disabled={!selected && selection.length>=3}
        aria-label={'Compare ' + titleOf(record)} onClick={() => toggle(record)}>
        {selected ? <Check size={15}/> : <Columns2 size={15}/>}{selected ? 'Selected' : 'Compare'}
    </button>;
}

export function SignCard({record,client,onOpen,selection,toggle}) {
    return <article className="pg-sign">
        <button className="pg-specimen" data-script={record.scriptKey} onClick={() => onOpen(record)}>
            <ObservationImage observation={record} client={client}/>
            <span><strong>{titleOf(record)}</strong><small>{record.scriptName || record.scriptKey || 'Unknown script'}</small></span>
        </button>
        {selection && <div className="pg-pick-row"><small>#{record.sourceObservationId}</small><CompareButton {...{record,selection,toggle}}/></div>}
    </article>;
}

function SelectField({field,rows,filters,set,caption}) {
    const names = groupByField(rows,field).map(([name]) => name);
    if (filters[field] && !names.includes(filters[field])) names.push(filters[field]);
    return <label>{label(field)}<select value={filters[field] || ''} onChange={e => set(field,e.target.value)}>
        <option value="">{caption}</option>
        {names.sort().map(name => <option key={name}>{name}</option>)}
    </select></label>;
}

function Filters({rows,filters,setFilters,partial}) {
    const set = (key,value) => setFilters(previous => ({...previous,...(key==='script' ? {scriptKey:''} : {}),[key]:value}));
    const common = {rows,filters,set};
    const [key,setKey] = useState(filters.scriptKey || '');
    function byKey(event) {
        event.preventDefault();
        setFilters(previous => ({...previous,script:'',scriptKey:key.trim()}));
    }
    return <section className="pg-filter">
        <div className="pg-filter-head">
            <label>Search observations<span className="pg-search"><Search size={17}/>
                <input type="search" placeholder="Sign, place, code or ID" value={filters.query || ''} onChange={e => set('query',e.target.value)}/></span></label>
            <SelectField field="script" {...common} caption="All scripts"/>
            <label>Missing or unverified<select value={filters.missingField || ''} onChange={e => set('missingField',e.target.value)}>
                <option value="">Any status</option>{fields.map(f => <option key={f} value={f}>{label(f)}</option>)}
            </select></label>
            <button aria-expanded={!!filters.advanced} onClick={() => set('advanced',!filters.advanced)}><SlidersHorizontal size={16}/>Filters</button>
            <button className="pg-link" onClick={() => { setKey(''); setFilters({}); }}>Reset</button>
        </div>
        {filters.advanced && <div className="pg-facets">
            {['language','site','region','material','object_type'].map(field => <SelectField key={field} {...common} field={field} caption="All"/>)}
            <label>From year<input type="number" placeholder="−1500" value={filters.from || ''} onChange={e => set('from',e.target.value)}/></label>
            <label>To year<input type="number" placeholder="−1000" value={filters.to || ''} onChange={e => set('to',e.target.value)}/></label>
            <label className="portal-check"><input type="checkbox" checked={!!filters.images} onChange={e => set('images',e.target.checked)}/>With images</label>
            <small>Use negative years for BCE. Dates include overlapping ranges.</small>
        </div>}
        {partial && filters.advanced && <form className="pg-by-key" onSubmit={byKey}>
            <label>Search all pages by script key<input pattern="[a-z][a-z0-9_\-]{1,79}" required maxLength={80} placeholder="e.g. linear-b" value={key} onChange={e=>setKey(e.target.value)}/></label>
            <button>Apply key</button>
        </form>}
        {partial && <p className="muted">Script and missing field search the release. Other filters and choices use loaded observations. Load more to expand them.</p>}
        <div className="pg-chips">
            {Object.entries(filters).filter(([key,v]) => v && !['advanced','query','script','missingField'].includes(key)).map(([key,value]) =>
                <button key={key} onClick={() => set(key,'')}>{key==='images' ? 'With images' : (key==='scriptKey'?'Script key':label(key)) + ' · ' + value}<X size={14}/></button>)}
        </div>
    </section>;
}

export default function Catalogue({collection,client,onOpen,selection,toggle,showCompare,filters,setFilters}) {
    const [list,setList] = useState(false);
    const base = collection.page?.observations || [];
    const script = filters.scriptKey || base.find(row => filters.script && (row.scriptName || row.scriptKey)===filters.script)?.scriptKey || '';
    const remote = Boolean((script || filters.missingField) && collection.page?.nextAfterId);
    const filtered = useCollection(client,script,filters.missingField,remote ? collection.page.releaseId : null);
    const active = remote ? filtered : collection;
    const rangeError = filters.from && filters.to && +filters.from > +filters.to;
    const results = rangeError ? [] : (active.page?.observations || []).filter(row => matches(row,filters));
    return <div className="pg-catalogue">
        <div className="pg-heading"><div><h2>Sign catalogue</h2><p>Open a sign to inspect its evidence or select up to three for comparison.</p></div>
            <div className="pg-switch">
                <button aria-label="Grid view" aria-pressed={!list} onClick={() => setList(false)}><LayoutGrid size={18}/></button>
                <button aria-label="List view" aria-pressed={list} onClick={() => setList(true)}><List size={18}/></button>
            </div>
        </div>
        <Filters rows={base} {...{filters,setFilters}} partial={!!collection.page?.nextAfterId}/>
        {rangeError && <p className="error" role="alert">The first year must be earlier than or equal to the last year.</p>}
        {selection.length>0 && <div className="pg-tray"><strong>{selection.length} of 3 selected</strong>
            {selection.map(r => <button key={r.id} onClick={() => toggle(r)} aria-label={'Remove '+titleOf(r)}>{r.symbolCode || '#'+r.sourceObservationId}<X size={15}/></button>)}
            <button className="portal-primary" onClick={showCompare}>Compare <ArrowRight size={17}/></button></div>}
        <Loading collection={active}/>
        {active.page?.releaseId != null && <>
            <p role="status">{results.length} {results.length===1?'observation':'observations'}{active.page.nextAfterId ? ' in loaded results' : ''}</p>
            <div className={'pg-signs' + (list ? ' pg-list' : '')}>
                {results.map(record => <SignCard key={record.id} {...{record,client,onOpen,selection,toggle}}/>)}
            </div>
            {!results.length && !active.loading && !active.error && !rangeError && <section>
                <p>No matching observations{active.page.nextAfterId && ' on these pages'}. Try another search or reset the filters.</p>
                <button onClick={() => setFilters({})}>Reset filters</button>
            </section>}
            {active.page.nextAfterId && !active.error && <button className="pg-more" disabled={active.loading} onClick={active.more}>Load more</button>}
        </>}
    </div>;
}

export function Inspector({record,client,selection,toggle,showCompare,close,openContributions}) {
    const dialog = useRef(null);
    const [editing,setEditing] = useState(false);
    const [saved,setSaved] = useState(false);
    useEffect(() => {
        const element = dialog.current;
        element.showModal();
        return () => element.close();
    }, []);
    return <dialog ref={dialog} className="pg-inspector" onCancel={close} aria-label={'Observation '+record.sourceObservationId}>
        <div className="pg-inspect-bar"><small>Observation #{record.sourceObservationId} · Revision {record.sourceRevision}</small>
            <button onClick={close} aria-label="Close observation"><X size={19}/></button></div>
        <div className="pg-inside">
            <div><h2>{titleOf(record)}</h2><p>{record.scriptName || record.scriptKey || 'Unknown script'} · {record.languageName || 'Language unknown'}</p>
                <ImageViewer record={record} client={client}/>
                <div className="portal-actions"><CompareButton {...{record,selection,toggle}}/>
                    {selection.length > 0 && <button onClick={showCompare}>View comparison ({selection.length})</button>}</div>
            </div>
            <div><div className="pg-switch">
                <button aria-pressed={!editing} onClick={() => setEditing(false)}>Evidence</button>
                <button aria-pressed={editing} onClick={() => setEditing(true)}>Suggest metadata</button>
            </div>
            {editing ? saved ? <div role="status"><p>Draft saved. Review your evidence before submitting it.</p>
                <div className="portal-actions"><button className="portal-primary" onClick={openContributions}>Open my contributions</button>
                    <button onClick={() => setSaved(false)}>New suggestion</button></div></div> :
                <DraftForm draftKey={'new:'+record.id+':'+record.sourceRevision} onSave={async (field,draft) => {
                    await client.create({observationId:record.id,sourceRevision:record.sourceRevision,field,draft});
                    setSaved(true);
                }}/> : <ObservationEvidence observation={record} client={client} compact/>}
            </div>
        </div>
    </dialog>;
}
