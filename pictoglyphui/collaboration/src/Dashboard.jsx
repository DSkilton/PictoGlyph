import React, {useEffect, useState} from 'react';
import {ArrowRight, ArrowUpRight, BookOpenCheck, Camera, ChevronLeft, ChevronRight, CircleDashed, ClipboardCheck, Image, Layers, MapPin, NotebookPen, ScrollText} from 'lucide-react';
import {groupByField, metadata} from './collection.js';
import {SignCard, Loading} from './Catalogue.jsx';
import {land, rivers} from './atlasGeometry.js';
import {bySite} from './atlasModel.js';
import {label} from './fields.js';

function Overview({rows,browse}) {
    const stats = [
        [Layers, 'Observations', rows.length, {}],
        [ScrollText, 'Writing systems', groupByField(rows,'script').length, {advanced:true}],
        [MapPin, 'Recorded sites', groupByField(rows,'site').length, {advanced:true}],
        [Image, 'With images', rows.filter(row => row.hasImage).length, {images:true}]
    ];
    return <div className="pg-stats">
        {stats.map(([Icon,title,value,filters]) => <button key={title} onClick={() => browse(filters)}>
            <i><Icon size={22}/></i><span><strong>{value.toLocaleString()}</strong>{title}</span>
        </button>)}
    </div>;
}

function Distribution({rows,browse}) {
    const [field, setField] = useState('script');
    const groups = groupByField(rows,field);
    const missing = rows.filter(row => metadata(row,field) == null).length;
    return <section className="pg-dist">
        <div className="row spread"><h3>Distribution</h3>
            <select aria-label="Group observations by" value={field} onChange={e => setField(e.target.value)}>
                {['script','region','material','site','language','object_type'].map(key => <option key={key} value={key}>{label(key)}</option>)}
            </select>
        </div>
        <div className="pg-bars">
            {groups.map(([name,count]) => <button key={name} onClick={() => browse({[field]:name,advanced:field!=='script'})}>
                <span>{name}</span><strong>{count}</strong>
                <svg aria-hidden="true" width="100%" height="7">
                    <rect width="100%" height="7" rx="3.5" fill="#edf0ed"/>
                    <rect width={count / rows.length * 100 + '%'} height="7" rx="3.5" fill="currentColor"/>
                </svg>
            </button>)}
        </div>
        {missing > 0 && <button className="pg-link" onClick={() => browse({missingField:field})}><CircleDashed size={16}/>{missing} missing or unverified <ArrowRight size={16}/></button>}
    </section>;
}

function ActivityLink({load,title,go,Icon}) {
    const [count,setCount] = useState('…');
    useEffect(() => {
        const controller = new AbortController();
        const {signal} = controller;
        load(0,signal).then(result => {
            if (!signal.aborted) setCount(result.contributions.length + (result.nextAfterId ? '+' : ''));
        }).catch(() => { if (!signal.aborted) setCount('—'); });
        return () => controller.abort();
    },[load]);
    return <button onClick={go}><Icon size={17}/>{title}<strong>{count}</strong><ChevronRight size={16}/></button>;
}

function Discover({records, go}) {
    return <div className="pg-discover">
        <button onClick={() => go('atlas')}>
            <svg viewBox="100 80 760 455" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
                <path d={land} fill="#d2e2d5" fillRule="evenodd" stroke="#96b8ad" strokeWidth="2"/>
                <path d={rivers} fill="none" stroke="#91b9b5" strokeWidth="3"/>
                {bySite(records).map(site => <circle key={site.name} cx={site.x} cy={site.y} r="10" fill="#277669" stroke="#fafffb" strokeWidth="4"/>)}
            </svg>
            <span>Atlas &amp; timeline <ArrowUpRight size={19}/></span>
        </button>
        <button onClick={() => go('graph')}>
            <svg viewBox="0 0 300 120" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
                <path d="M-5 20 60 52 88 1M19 100 60 52 114 99 150 60 88 1M60 52 150 60 210 28 286 44 238 88 210 28 197 130 150 60 238 88 298 125M114 99 197 130M19 100 114 99" fill="none" stroke="#3f8175" strokeWidth="1.1"/>
                {[[60,52,9],[88,1,6],[19,100,5],[114,99,6],[210,28,10],[286,44,6],[238,88,8]].map(([x,y,r],i) =>
                    <circle key={i} cx={x} cy={y} r={r} fill={i%3===0?'#deb77c':'#92c6b9'} stroke="#144942" strokeWidth="2"/>)}
                <circle cx="150" cy="60" r="24" fill="#f9f2de"/>
                <image href="/assets/signs/eg-03.svg" x="135" y="45" height="30" width="30"/>
            </svg>
            <span>Knowledge graph <ArrowUpRight size={19}/></span>
        </button>
    </div>;
}

function Gallery({rows,client,onOpen}) {
    const [offset,setOffset] = useState(0);
    const count = Math.min(rows.length,4);
    return <section className="pg-gallery">
        <div className="row spread"><h3>Sign gallery</h3>
            {rows.length>count && <div className="row">
                <button aria-label="Previous signs" onClick={() => setOffset((offset + rows.length - count)%rows.length)}><ChevronLeft size={18}/></button>
                <button aria-label="Next signs" onClick={() => setOffset((offset+count)%rows.length)}><ChevronRight size={18}/></button>
            </div>}
        </div>
        <div className="pg-signs">{Array.from({length:count}, (_,i) => {
            const row = rows[(offset+i)%rows.length];
            return <SignCard key={row.id} record={row} client={client} onOpen={onOpen}/>;
        })}</div>
    </section>;
}

export default function Dashboard({collection,client,demo,reviewer,go,browse,onOpen}) {
    const rows = collection.page?.observations ?? [];
    return <>
        <div className="pg-heading"><div><h2>Research dashboard</h2>
            <p>{demo ? 'Explore the sample collection and try a research task.' : collection.page?.nextAfterId ?
                'Overview of ' + rows.length + ' loaded observations. Open the catalogue to load more.' : 'Your published collection and research activity.'}</p></div>
            <div className="row"><button onClick={() => go('photo')}><Camera size={18}/>{demo?'Try a photo':'Open Photo Lab'}</button>
                <button className="portal-primary" onClick={() => browse({})}>Browse catalogue <ArrowRight size={17}/></button></div>
        </div>
        <button className="pg-study-link" onClick={() => go('findings')}>
            <span><BookOpenCheck size={19}/> Research findings</span>
            <strong>What worked, what failed and why?</strong>
            <span>Explore <ArrowRight size={18}/></span>
        </button>
        <Loading collection={collection}/>
        {rows.length>0 && <Overview {...{rows,browse}}/>}
        <div className="pg-board">
            {rows.length>0 && <><Gallery {...{rows,client,onOpen}}/><Distribution {...{rows,browse}}/></>}
            {demo && rows.length>0 && <Discover records={rows} go={go}/>}
            <section className="pg-activity">
                <h3>My work</h3>
                <ActivityLink load={client.mine} title="My contributions" go={() => go('contributions')} Icon={NotebookPen}/>
                {reviewer && <ActivityLink load={client.pending} title="Review queue" go={() => go('review')} Icon={ClipboardCheck}/>}
                <button onClick={() => browse({missingField:'material'})}><CircleDashed size={17}/>Find missing materials <ChevronRight size={16}/></button>
            </section>
        </div>
    </>;
}
