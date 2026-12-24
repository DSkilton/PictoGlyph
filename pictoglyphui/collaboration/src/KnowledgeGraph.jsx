import React, {useLayoutEffect, useMemo, useRef, useState} from 'react';
import {ArrowLeft, ArrowRight, ChevronLeft, ChevronRight, Earth, ImageOff, Languages, Layers, MapPin, Network, ScrollText} from 'lucide-react';
import {connections} from './graphModel.js';
import {dates} from './atlasModel.js';
import {label} from './fields.js';
import './graph.css';

const icons = {script: ScrollText, language: Languages, site: MapPin, region: Earth, material: Layers};
const groupSize = 3;

function Sign({record, client}) {
    const url = record.hasImage && client.image(record.id);
    const [failed, setFailed] = useState(null);
    return url && url !== failed ? <img src={url} alt="" onError={() => setFailed(url)}/> : <ImageOff aria-label="Image unavailable" size={24}/>;
}

function Edges({selected, offset}) {
    const layer = useRef(null);
    const [lines, setLines] = useState([]);
    useLayoutEffect(() => {
        const root = layer.current.parentElement;
        function draw() {
            const area = root.getBoundingClientRect();
            function centre(node) {
                const rect = node.getBoundingClientRect();
                return {x: rect.left + rect.width / 2 - area.left, y: rect.top + rect.height / 2 - area.top};
            }
            const start = centre(root.querySelector('.kg-focus'));
            const joint = root.querySelector('.kg-context[aria-pressed="true"]');
            const branch = joint && centre(joint);
            setLines(Array.from(root.querySelectorAll('.kg-context, .kg-match'), node => {
                const shared = node.classList.contains('kg-match');
                return {from: shared ? branch : start, to: centre(node), type: shared ? 'shared' : node === joint ? 'selected' : 'recorded'};
            }));
        }
        draw();
        const observer = new ResizeObserver(draw);
        observer.observe(root);
        return () => observer.disconnect();
    }, [selected, offset]);
    return <svg ref={layer} className="kg-edges" aria-hidden="true" width="100%" height="100%">
        {lines.map(({from, to, type}, i) => <line key={i} x1={from.x} y1={from.y} x2={to.x} y2={to.y} className={'kg-' + type}/>)}
    </svg>;
}

function Diagram({record, facets, selected, offset, client, follow, select, onOpen}) {
    const others = facets.filter(f => f !== selected);
    const matches = selected?.matches.slice(offset, offset + groupSize) ?? [];
    return <div className="kg-surface" role="group" aria-label="Connections between observations">
        <div className="kg-canvas" data-count={others.length} data-shown={matches.length}>
            <Edges selected={selected} offset={offset}/>
            <button className="kg-focus" type="button" aria-label={'Open ' + record.title + ' in the catalogue'} onClick={() => onOpen(record)}>
                <Sign record={record} client={client}/><span>{record.symbolCode}</span>
            </button>
            {facets.map(facet => {
                const Icon = icons[facet.field];
                return <button type="button" key={facet.field} className={'kg-context kg-' + facet.field}
                    aria-pressed={facet === selected} data-slot={others.indexOf(facet)}
                    onClick={() => select(facet.field)}>
                    <span><Icon size={16} aria-hidden="true"/>{facet.label}</span>
                    {facet.value}
                </button>;
            })}
            {matches.map((other, i) => <button type="button" key={other.id} className="kg-match" data-slot={i}
                onClick={() => follow(other)} title={other.title} aria-label={'Explore ' + other.symbolCode + ', ' + other.title + ', same ' + selected.field}>
                <Sign record={other} client={client}/><span>{other.symbolCode}</span>
            </button>)}
        </div>
    </div>;
}

function Evidence({record, selected, onOpen, client}) {
    return <aside className="kg-panel" aria-label="Connection details">
        <div className="kg-record">
            <Sign record={record} client={client}/>
            <div><span>{record.symbolCode} · #{record.sourceObservationId}</span><h3>{record.title}</h3></div>
        </div>
        <dl>
            <dt>Script</dt><dd>{record.scriptName || record.scriptKey || 'Unknown'}</dd>
            <dt>Site</dt><dd>{record.site || 'Unknown'}</dd>
            <dt>Date range</dt><dd>{Number.isInteger(record.dateFrom) && Number.isInteger(record.dateTo) ? dates(record) : 'Unknown'}</dd>
        </dl>
        <button type="button" className="kg-open" onClick={() => onOpen(record)}>Open observation <ArrowRight size={16} aria-hidden="true"/></button>
        <div className="kg-evidence">
            <h4><Network size={17} aria-hidden="true"/>Connection evidence</h4>
            {selected ? <>
                <p className="kg-value">{selected.label} · {selected.value}</p>
                {selected.assertion?.status && <span className="kg-status">{label(selected.assertion.status).toLowerCase()}</span>}
                {selected.assertion?.evidence && selected.assertion.evidence !== record.sourceCitation && <p>{selected.assertion.evidence}</p>}
                <p>{selected.matches.length === 0 ? 'No other sample observations share this ' + selected.field + '.' :
                    selected.matches.length === 1 ? 'One other observation shares this ' + selected.field + '.' :
                    selected.matches.length + ' other observations share this ' + selected.field + '.'}</p>
            </> : <p>This sign has no recorded links in the sample.</p>}
            <h4>Source</h4><p>{record.sourceCitation}</p>
        </div>
    </aside>;
}

export default function KnowledgeGraph({records, onOpen, client}) {
    const [trail, setTrail] = useState([{id: records[0]?.id, field: 'script', offset: 0}]);
    const {id, field, offset} = trail.at(-1);
    const record = records.find(item => item.id === id) || records[0];
    const facets = useMemo(() => connections(records, record), [records, record]);
    const selected = facets.find(item => item.field === field) || facets[0];
    const count = selected?.matches.length ?? 0;
    const focus = useRef(null);

    function follow(next) {
        if (!next || next.id === record.id) return;
        setTrail(previous => [...previous, {id: next.id, field: selected?.field, offset: 0}]);
        focus.current.focus({preventScroll: true});
    }

    function update(field, offset = 0) {
        setTrail(previous => [...previous.slice(0, -1), {id: record.id, field, offset}]);
    }

    if (!record) return <p role="status">No sample observations to explore.</p>;
    return <div className="kg-page">
        <h2>Knowledge graph</h2>
        <p>Choose a field to find observations that share it. Select a linked sign to follow its connections.</p>
        <div className="kg-layout">
            <div className="kg-board">
                <div className="kg-toolbar">
                    <button type="button" disabled={trail.length < 2} onClick={() => setTrail(previous => previous.slice(0, -1))}>
                        <ArrowLeft size={16} aria-hidden="true"/>Back
                    </button>
                    <label>Focus sign
                        <select ref={focus} value={record.id} onChange={event => follow(records.find(item => String(item.id) === event.target.value))}>
                            {records.map(item => <option key={item.id} value={item.id}>{item.symbolCode} · {item.title}</option>)}
                        </select>
                    </label>
                </div>
                <Diagram record={record} facets={facets} selected={selected} offset={offset} client={client}
                    follow={follow} select={update} onOpen={onOpen}/>
                <div className="kg-footer">
                    <div className="kg-key"><span>Recorded field</span><span>Shared value</span></div>
                    <div className="kg-pager">
                        <span role="status">{record.symbolCode} · {selected?.label || 'No field'} · {count > groupSize && (offset + 1) + '–' + Math.min(offset + groupSize, count) + ' of '}{count} {count === 1 ? 'match' : 'matches'}</span>
                        {count > groupSize && <>
                            <button type="button" aria-label="Previous matches" disabled={offset === 0}
                                onClick={() => update(selected.field, offset - groupSize)}><ChevronLeft size={16}/></button>
                            <button type="button" aria-label="Next matches" disabled={offset + groupSize >= count}
                                onClick={() => update(selected.field, offset + groupSize)}><ChevronRight size={16}/></button>
                        </>}
                    </div>
                </div>
            </div>
            <Evidence record={record} client={client} selected={selected} onOpen={onOpen}/>
        </div>
        <p className="kg-note">Links show matching fields in the fictional sample. A shared value alone cannot establish a historical relationship.</p>
    </div>;
}
