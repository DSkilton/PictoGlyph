import React, {useRef, useState} from 'react';
import {ZoomIn, ZoomOut, RotateCw, Maximize2, X, Layers, Plus, ImageOff, Columns2} from 'lucide-react';
import {changeView, comparisonRows, initialView} from './comparison.js';
import {label} from './fields.js';
import {titleOf} from './collection.js';
import './compare.css';

const keys = {
    ArrowLeft: {dx: -12}, ArrowRight: {dx: 12}, ArrowUp: {dy: -12}, ArrowDown: {dy: 12},
    '+': {zoom: 25}, '=': {zoom: 25}, '-': {zoom: -25}, '0': 'reset', r: 'rotate'
};

function reference(record) {
    return '#' + record.sourceObservationId;
}

function Tool({icon: Icon, text, onClick, disabled}) {
    return <button type="button" className="pg-tool" aria-label={text} title={text} onClick={onClick} disabled={disabled}>
        <Icon aria-hidden="true" size={17}/>
    </button>;
}

function ImageStage({layers, views, opacity, adjust, onFailure}) {
    const drag = useRef(null);
    const description = layers.map(({record}) => [titleOf(record), reference(record)].filter(Boolean).join(' ')).join(' overlaid with ');

    function start(event) {
        if (event.button !== 0 || !event.isPrimary) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = {x: event.clientX, y: event.clientY, id: event.pointerId};
    }

    function move(event) {
        if (drag.current?.id !== event.pointerId) return;
        const scale = event.currentTarget.getScreenCTM()?.a || 1;
        adjust({dx: (event.clientX - drag.current.x) / scale, dy: (event.clientY - drag.current.y) / scale});
        drag.current.x = event.clientX;
        drag.current.y = event.clientY;
    }

    function keyboard(event) {
        if (event.altKey || event.metaKey || event.ctrlKey || !Object.hasOwn(keys, event.key)) return;
        event.preventDefault();
        adjust(keys[event.key]);
    }

    return <svg className="pg-stage" viewBox="-350 -210 700 420" tabIndex={0} role="img"
        aria-label={description + '. Drag or use arrow keys to pan. Plus and minus zoom, R rotates, 0 resets.'}
        onPointerDown={start} onPointerMove={move} onLostPointerCapture={() => { drag.current = null; }} onKeyDown={keyboard}>
        {layers.map(({record, src}, index) => {
            const {zoom, rotation, x, y} = views[index];
            const [width, height] = rotation % 180 ? [360, 600] : [600, 360];
            return <image key={record.id} href={src} x={-width / 2} y={-height / 2} width={width} height={height}
                transform={`translate(${x} ${y}) rotate(${rotation}) scale(${zoom / 100})`} opacity={index === 0 ? 1 : opacity / 100}
                preserveAspectRatio="xMidYMid meet" onError={() => onFailure(record)}/>;
        })}
    </svg>;
}

function Viewer({records, client}) {
    const [views, setViews] = useState(() => records.map(() => initialView));
    const [active, setActive] = useState(records.length - 1);
    const [opacity, setOpacity] = useState(50);
    const [failure, setFailure] = useState(null);
    const [expanded, setExpanded] = useState(false);
    const dialog = useRef(null);
    const layers = records.map(record => ({record, src: record.hasImage ? client.image(record.id) : null}));
    const names = records.map(reference).join(' and ');

    function adjust(action) {
        setViews(current => current.map((view, i) => i === active ? changeView(view, action) : view));
    }

    function reportFailure(record) {
        dialog.current?.close();
        setFailure(record);
    }

    if (failure || layers.some(layer => !layer.src)) {
        return <div className="pg-no-image" role="status">
            <ImageOff aria-hidden="true" size={24}/>
            {failure ? 'Image unavailable for ' + reference(failure) : 'No cleared image'}
            {failure && <button type="button" onClick={() => setFailure(null)}>Retry</button>}
        </div>;
    }

    const {zoom, rotation} = views[active];
    const controls = inDialog => <>
        <ImageStage layers={layers} views={views} opacity={opacity} adjust={adjust} onFailure={reportFailure}/>
        {layers.length === 2 && <div className="pg-blend">
            <div className="pg-choice" role="group" aria-label="Choose an image to adjust">
                Adjust
                {records.map((record, i) => <button type="button" key={record.id} aria-pressed={i === active} onClick={() => setActive(i)}>{reference(record)}</button>)}
            </div>
            <label>Opacity of {reference(records[1])} · {opacity}%
                <input type="range" min="0" max="100" value={opacity} onChange={event => setOpacity(Number(event.target.value))}/>
            </label>
        </div>}
        <div className="pg-view-tools">
            <Tool icon={ZoomOut} text="Zoom out" disabled={zoom === 50} onClick={() => adjust({zoom: -25})}/>
            <output aria-label="Zoom and rotation">{zoom}%{rotation ? ' · ' + rotation + '°' : ''}</output>
            <Tool icon={ZoomIn} text="Zoom in" disabled={zoom === 400} onClick={() => adjust({zoom: 25})}/>
            <Tool icon={RotateCw} text="Rotate clockwise" onClick={() => adjust('rotate')}/>
            <button type="button" onClick={() => adjust('reset')}>Reset</button>
            {!inDialog && <Tool icon={Maximize2} text="Enlarge image" onClick={() => {dialog.current.showModal(); setExpanded(true);}}/>}
        </div>
    </>;

    return <div className="pg-viewer" role="group" aria-label={'Image viewer for ' + names}>
        {controls(false)}
        <dialog ref={dialog} className="pg-image-dialog" aria-label={'Enlarged image for ' + names} onClose={() => setExpanded(false)}>
            <div className="pg-dialog-top">
                <strong>Viewing {names}</strong>
                <span>Drag or use arrow keys to pan</span>
                <Tool icon={X} text="Close enlarged image" onClick={() => dialog.current.close()}/>
            </div>
            {expanded && controls(true)}
        </dialog>
    </div>;
}

export function ImageViewer({record, client}) {
    return <Viewer key={record.id} records={[record]} client={client}/>;
}

function CompareMetadata({records}) {
    const [onlyDifferences, setOnlyDifferences] = useState(false);
    const rows = comparisonRows(records).filter(row => row.different || !onlyDifferences);
    return <section className="pg-compare-panel">
        <div className="pg-compare-row">
            <h3>Metadata</h3>
            <label className="pg-difference-toggle"><input type="checkbox" checked={onlyDifferences}
                onChange={event => setOnlyDifferences(event.target.checked)}/>Show differences only</label>
        </div>
        {rows.length === 0 ? <p role="status">No differences in recorded values or evidence status.</p> :
            <div className="pg-matrix" role="region" tabIndex={0} aria-label="Observation metadata">
                <table>
                    <thead><tr><th scope="col">Field</th>{records.map(r => <th scope="col" key={r.id}>{reference(r)}</th>)}</tr></thead>
                    <tbody>{rows.map(row => <tr key={row.field} className={row.different ? 'pg-diff' : ''}>
                        <th scope="row">{row.name}</th>
                        {row.cells.map((entries, i) => <td key={records[i].id}>
                            {!entries.length && <em>Not recorded</em>}
                            {entries.map(({text, status, scope}, j) => <div key={j}>
                                {text}{(status || scope) && <small>{[status && label(status.toLowerCase()), scope].filter(Boolean).join(' · ')}</small>}
                            </div>)}
                        </td>)}
                    </tr>)}</tbody>
                </table>
            </div>}
    </section>;
}

function Overlay({records, client}) {
    const [choice, setChoice] = useState(0);
    const pairs = records.flatMap((base, i) => records.slice(i + 1).map(top => [base, top]));
    return <section className="pg-compare-panel">
        {pairs.length > 1 && <div role="group" aria-label="Overlay pair" className="pg-choice">
            {pairs.map(([base, top], i) => <button type="button" key={i} aria-pressed={choice === i} onClick={() => setChoice(i)}>
                {reference(base)} + {reference(top)}
            </button>)}
        </div>}
        <Viewer key={choice} records={pairs[choice]} client={client}/>
        <small>Drag to align the selected image. Each crop fits the frame independently. Physical scale may differ.</small>
    </section>;
}

export default function Compare({records, client, onRemove, onOpen, onBrowse}) {
    const [overlay, setOverlay] = useState(false);
    const eligible = records.filter(r => r.hasImage && client.image(r.id));
    const combined = eligible.length > 1 && overlay;

    return <div className="pg-compare">
        <div className="pg-compare-row">
            <div><h2>Compare signs</h2><p>Inspect two or three observations, their sources and the differences in their metadata.</p></div>
            {records.length < 3 && <button type="button" className="portal-primary" onClick={onBrowse}><Plus aria-hidden="true" size={16}/>Add observation</button>}
        </div>
        {records.length === 0 && <section className="pg-compare-empty">
            <Columns2 aria-hidden="true" size={32}/><h3>Choose your first observation</h3>
            <p>Use Compare in the catalogue to select the signs you want to study together.</p>
        </section>}
        {records.length >= 2 && <div className="pg-choice" role="group" aria-label="Comparison view">
            <button type="button" aria-pressed={!combined} onClick={() => setOverlay(false)}><Columns2 aria-hidden="true" size={16}/>Side by side</button>
            <button type="button" aria-pressed={combined} disabled={eligible.length < 2} onClick={() => setOverlay(true)}><Layers aria-hidden="true" size={16}/>Overlay</button>
            {eligible.length < 2 && <small>Overlay requires two cleared images.</small>}
        </div>}
        {combined && <Overlay key={eligible.map(r => r.id).join('-')} records={eligible} client={client}/>}
        {records.length > 0 && <div className="pg-comparison-cards">
            {records.map(r => <section className="pg-compare-card" key={r.id}>
                <div className="pg-compare-row">
                    <div className="pg-card-identity"><strong>{titleOf(r)}</strong><small>{reference(r)} · {r.scriptName || r.scriptKey || 'Script unknown'}</small></div>
                    <Tool icon={X} text={'Remove ' + reference(r)} onClick={() => {setOverlay(false); onRemove(r);}}/>
                </div>
                {!combined && <ImageViewer record={r} client={client}/>}
                <details><summary>Source and rights</summary>
                    <p>{r.sourceCitation || 'Source not recorded'}</p><p>{r.rightsEvidence || 'Rights not recorded'}</p>
                    <small>{r.releaseKey} · Revision {r.sourceRevision}</small>
                </details>
                <button type="button" onClick={() => onOpen(r)}>Open observation {reference(r)}</button>
            </section>)}
            {records.length === 1 && <button type="button" className="pg-compare-next" onClick={onBrowse}><Plus aria-hidden="true" size={20}/>Choose a second observation</button>}
        </div>}
        {records.length > 1 && <CompareMetadata records={records}/>}
    </div>;
}
