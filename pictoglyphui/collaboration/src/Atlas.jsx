import React, {useEffect, useRef, useState} from 'react';
import {ArrowUpRight, MapPin, Maximize2, Minus, Plus, RotateCcw, X} from 'lucide-react';
import {bySite, camera, dates, extent, height, histogram, overlaps, positionMarkers, width, year} from './atlasModel.js';
import {land, rivers, water} from './atlasGeometry.js';
import './atlas.css';

function Geography() {
    return <g aria-hidden="true" className="atlas-geography">
        <path d={land} fill="#f4edda" stroke="#a2b6a4" strokeWidth="1" fillRule="evenodd"/>
        <path d={water} fill="#c5dfdf"/>
        <path d={rivers} stroke="#92c3c6" strokeWidth="1.8" fill="none" strokeLinecap="round"/>
        <path d="M44 0v598 M154 0v598 M264 0v598 M374 0v598 M484 0v598 M594 0v598 M704 0v598 M814 0v598 M924 0v598 M0 78h968 M0 208h968 M0 338h968 M0 468h968" stroke="#607b72" strokeOpacity=".19" strokeDasharray="3 4"/>
        <g className="atlas-region">
            <text x="450" y="92">Anatolia</text>
            <text x="177" y="450">Sahara</text>
            <text x="662" y="464">Arabian Desert</text>
        </g>
        <g className="atlas-sea">
            <text x="175" y="250">Mediterranean Sea</text>
            <text x="500" y="21">Black Sea</text>
            <text transform="translate(528 536) rotate(58)">Red Sea</text>
        </g>
    </g>;
}

function SiteNames({markers, scale}) {
    const occupied = markers.map(({cx, cy}) => ({x: cx, y: cy, w: 18 * scale, h: 18 * scale}));
    return <g className="atlas-names" aria-hidden="true" pointerEvents="none">
        {markers.map(({cx, cy, name}) => {
            const w = name.length * 4 * scale;
            const h = 10 * scale;
            const horizontal = w + 20 * scale;
            const vertical = h + 20 * scale;
            const places = [[cx + horizontal, cy], [cx - horizontal, cy], [cx, cy - vertical], [cx, cy + vertical]];
            const placement = places.find(([x, y]) => x - w > 0 && x + w < width && y - h > 0 && y + h < height &&
                !occupied.some(item => Math.abs(item.x - x) < item.w + w && Math.abs(item.y - y) < item.h + h));
            if (!placement) return null;
            const [x, y] = placement;
            occupied.push({x, y, w, h});
            return <text key={name} transform={`translate(${x} ${y}) scale(${scale})`} y="4">{name}</text>;
        })}
    </g>;
}

function SiteMap({sites, selected, onSelect, highlighted}) {
    const [view, setView] = useState(camera);
    const [active, setActive] = useState(null);
    const [pixels, setPixels] = useState(width);
    const panel = useRef(null);
    const drag = useRef(null);
    useEffect(() => {
        const observer = new ResizeObserver(([entry]) => setPixels(entry.contentRect.width));
        observer.observe(panel.current);
        return () => observer.disconnect();
    }, []);
    const {x, y, zoom} = view;
    const halfWidth = width / zoom / 2;
    const halfHeight = height / zoom / 2;
    const scale = Math.min(2.6, width / Math.max(pixels, 1)) / zoom;
    const visible = positionMarkers(sites, view, scale);
    const caption = visible.find(site => site.name === (active || highlighted || selected));

    function magnify(step) {
        const target = visible.find(site => site.name === selected) || view;
        setView(camera(target.x, target.y, zoom + step));
    }

    function begin(e) {
        if (zoom === 1 || !e.isPrimary || e.button !== 0 || e.target.closest('[role=button]')) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = {id: e.pointerId, left: e.clientX, top: e.clientY, x, y};
    }

    function pan(e) {
        const from = drag.current;
        if (from?.id !== e.pointerId) return;
        const scale = e.currentTarget.getScreenCTM().a;
        setView(camera(from.x + (from.left - e.clientX) / scale, from.y + (from.top - e.clientY) / scale, zoom));
    }

    function keyboard(e) {
        const steps = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
        if (zoom === 1 || !Object.hasOwn(steps, e.key)) return;
        e.preventDefault();
        const [dx, dy] = steps[e.key];
        setView(camera(x + dx * 90 / zoom, y + dy * 90 / zoom, zoom));
    }

    return <div className="atlas-map" ref={panel}>
        <svg className={zoom > 1 ? 'can-pan' : ''} viewBox={[x - halfWidth, y - halfHeight, halfWidth * 2, halfHeight * 2].join(' ')}
            role="group" tabIndex={zoom > 1 ? 0 : -1} aria-label="Sample sites. Select a marker to filter observations. When zoomed, drag or use the arrow keys to move."
            onPointerDown={begin} onPointerMove={pan} onLostPointerCapture={() => { drag.current = null; }} onKeyDown={keyboard}>
            <Geography/>
            <g fill="#3a615d" stroke="#3a615d" strokeWidth={scale} pointerEvents="none" aria-hidden="true">
                {visible.map(site => <g key={site.name}>
                    <line x1={site.x} y1={site.y} x2={site.cx} y2={site.cy}/>
                    <circle cx={site.x} cy={site.y} r={2.1 * scale}/>
                </g>)}
            </g>
            {pixels >= 625 && zoom === 1 && <SiteNames markers={visible} scale={scale}/>}
            {visible.map(site => <g className="atlas-marker" key={site.name} role="button" tabIndex={0} aria-pressed={site.name === selected}
                transform={`translate(${site.cx} ${site.cy}) scale(${scale})`} aria-label={`${site.name}, ${site.count} ${site.count === 1 ? 'observation' : 'observations'}`}
                onFocus={() => setActive(site.name)} onBlur={() => setActive(null)} onPointerEnter={() => setActive(site.name)} onPointerLeave={() => setActive(null)}
                onClick={() => onSelect(site.name)} onKeyDown={e => {
                    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(site.name); }
                }}>
                <circle r="18" fill="transparent"/>
                <circle className="atlas-halo" r={site === caption ? 23 : 18}/>
                <circle className="atlas-dot" r="13"/>
                <text textAnchor="middle" y="5">{site.count}</text>
            </g>)}
        </svg>
        <div className="atlas-zoom">
            <button aria-label="Zoom in" disabled={zoom === 4} onClick={() => magnify(1)}><Plus size={17}/></button>
            <button aria-label="Zoom out" disabled={zoom === 1} onClick={() => magnify(-1)}><Minus size={17}/></button>
            <button aria-label="Fit all sites" disabled={zoom === 1} onClick={() => setView(camera())}><Maximize2 size={16}/></button>
        </div>
        <div className="atlas-caption"><MapPin size={15}/>{caption?.name || (zoom > 1 ? 'Drag to move' : 'Select a site')}</div>
        <small>Modern geography · Natural Earth</small>
    </div>;
}

function Timeline({records, limits, range, onRange}) {
    const [first, last] = limits;
    const [start, end] = range;
    const bins = histogram(records, limits);
    const peak = Math.max(...bins.map(bin => bin.count), 1);
    const position = n => (n - first) / (last - first) * 1000;
    return <div className="atlas-time">
        <div className="atlas-row"><h3>Timeline</h3><strong>{dates({dateFrom: start, dateTo: end})}</strong></div>
        <div className="atlas-bars">
            <svg viewBox="0 0 1000 50" preserveAspectRatio="none" role="img" aria-label="Number of observations overlapping each time interval">
                {bins.map(bin => {
                    const size = 46 * bin.count / peak;
                    return <rect key={bin.start} x={position(bin.start) + 2} width={1000 / bins.length - 4} height={size} y={49 - size}
                        rx="3" fill={bin.start <= end && bin.end >= start ? '#80b8ab' : '#e4e8e6'}>
                        <title>{dates({dateFrom: bin.start, dateTo: bin.end})} · {bin.count}</title>
                    </rect>;
                })}
            </svg>
        </div>
        <div className="atlas-sliders">
            <svg viewBox="0 0 1000 6" preserveAspectRatio="none" aria-hidden="true">
                <path d="M0 3H1000" stroke="#dce4df" strokeWidth="5"/>
                <line x1={position(start)} x2={position(end)} y1="3" y2="3" stroke="currentColor" strokeWidth="5"/>
            </svg>
            <input type="range" aria-label="Start year" aria-valuetext={year(start)} min={first} max={last} value={start}
                onChange={e => onRange([Math.min(+e.target.value, end - 1), end])}/>
            <input type="range" aria-label="End year" aria-valuetext={year(end)} min={first} max={last} value={end}
                onChange={e => onRange([start, Math.max(+e.target.value, start + 1)])}/>
        </div>
        <div className="atlas-row atlas-extent"><span>{year(first)}</span><span>{year(last)}</span></div>
        <p>Drag either handle to include observations that overlap the selected years.</p>
    </div>;
}

export default function Atlas({records, client, onOpen}) {
    const [script, setScript] = useState('');
    const [range, setRange] = useState(null);
    const [selected, setSelected] = useState(null);
    const [highlighted, setHighlighted] = useState(null);
    const [resetId, setResetId] = useState(0);
    if (!records.length) return <p>No sample sites available.</p>;

    const scripts = new Map(records.map(r => [r.scriptKey, r.scriptName]));
    const limits = extent(records);
    const candidates = records.filter(r => !script || r.scriptKey === script);
    const filtered = candidates.filter(r => overlaps(r, ...(range || limits)));
    const sites = bySite(filtered);
    const results = filtered.filter(r => !selected || r.site === selected).sort((a, b) => a.dateFrom - b.dateFrom);

    function reset() {
        setScript('');
        setRange(null);
        setSelected(null);
        setHighlighted(null);
        setResetId(i => i + 1);
    }

    return <div className="atlas">
        <div className="atlas-row atlas-head">
            <div><h2>Atlas &amp; timeline</h2><p>Explore fictional observations across the eastern Mediterranean and Near East.</p></div>
            <div className="atlas-tools">
                <select aria-label="Filter by script" value={script} onChange={e => { setScript(e.target.value); setSelected(null); setResetId(i => i + 1); }}>
                    <option value="">All scripts</option>
                    {Array.from(scripts, ([key, name]) => <option key={key} value={key}>{name}</option>)}
                </select>
                <select aria-label="Filter by site" value={selected || ''} onChange={e => { setSelected(e.target.value || null); setResetId(i => i + 1); }}>
                    <option value="">All sites</option>
                    {bySite(candidates).map(site => <option key={site.name}>{site.name}</option>)}
                </select>
                <button onClick={reset}><RotateCcw size={15}/> Reset</button>
            </div>
        </div>
        <div className="atlas-layout">
            <div className="atlas-card">
                <SiteMap key={resetId} sites={sites} selected={selected} onSelect={name => setSelected(name === selected ? null : name)} highlighted={highlighted}/>
                <Timeline records={selected ? candidates.filter(r => r.site === selected) : candidates} limits={limits} range={range || limits} onRange={setRange}/>
            </div>
            <div className="atlas-results atlas-card">
                <div className="atlas-row">
                    <h3>Observations</h3>
                    <span role="status">{results.length} {selected ? 'at ' + selected : 'across ' + sites.length + (sites.length === 1 ? ' site' : ' sites')}</span>
                </div>
                {selected && <button className="atlas-clear" onClick={() => setSelected(null)} aria-label={'Clear site filter for ' + selected}>{selected}<X size={15}/></button>}
                {results.length === 0 && <div className="atlas-empty"><p>No observations match the selected dates and filters.</p><button onClick={reset}>Reset filters</button></div>}
                <div className="atlas-list" key={selected + script}>
                    {results.map(r => <button key={r.id} onClick={() => onOpen(r)} onPointerEnter={() => setHighlighted(r.site)} onPointerLeave={() => setHighlighted(null)}
                        onFocus={() => setHighlighted(r.site)} onBlur={() => setHighlighted(null)}>
                        <img alt="" src={client.image(r.id)} loading="lazy"/>
                        <span><strong>{r.title || r.symbolCode}</strong><small>{r.site} · {dates(r)}</small><small>{r.scriptName}</small></span>
                        <ArrowUpRight size={17}/>
                    </button>)}
                </div>
            </div>
        </div>
    </div>;
}
