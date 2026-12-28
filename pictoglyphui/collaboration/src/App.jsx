import React, {lazy, Suspense, useEffect, useRef, useState} from 'react';
import {ArrowRight, ArrowUpRight, BookOpen, BookOpenCheck, Camera, CheckCheck, ChevronDown, Columns2, FlaskConical, LayoutDashboard, LibraryBig, LogOut, Map, Menu, Network, PenLine, UserRound, X} from 'lucide-react';
import {api} from './api.js';
import AuthScreen from './AuthScreen.jsx';
import Catalogue, {Inspector} from './Catalogue.jsx';
import Dashboard from './Dashboard.jsx';
import Compare from './Compare.jsx';
import ContributionPages from './ContributionPages.jsx';
import Profile from './Profile.jsx';
import {DraftSession} from './DraftSession.jsx';
import {useCollection} from './useCollection.js';

const Atlas = lazy(() => import('./Atlas.jsx'));
const KnowledgeGraph = lazy(() => import('./KnowledgeGraph.jsx'));
const Findings = lazy(() => import('./Findings.jsx'));
const Photo = lazy(() => import('./Photo.jsx'));

function Brand() {
    return <h1 className="pg-brand">
        <svg width="37" height="37" viewBox="0 0 40 40" aria-hidden="true">
            <rect width="40" height="40" rx="10" fill="#104d47"/>
            <g fill="none" stroke="#f9f5de" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M6 20Q18 7 32 19Q20 31 6 20ZM7 13Q18 4 33 14M12 24v7M18 25q3 8 10 6q4-1 2-4l-3 1"/>
                <circle cx="18" cy="19.8" r="4" fill="#f1cc8a" stroke="none"/>
            </g>
        </svg>Picto<span>Glyph</span>
    </h1>;
}

function Welcome({openDemo, signedIn, preview}) {
    if (preview) return <section className="portal-panel"><h2>Academic preview</h2>
        <p>Inspect the academic pages with a fictional reviewer account. This preview is read-only.</p>
        <button className="portal-primary" onClick={() => signedIn()}>Sign in to preview</button></section>;
    return <div className="pg-welcome">
        <div className="pg-intro">
            <span className="pg-kicker"><BookOpen size={17}/> Academic collaboration</span>
            <h2>Explore ancient writing in context.</h2>
            <p>Compare signs, trace where they appear and contribute evidence to the shared catalogue.</p>
            {openDemo && <>
                <button className="pg-try" onClick={openDemo}>Explore interactive sample <ArrowRight size={18}/></button>
                <small>Fictional records · No account needed · Changes reset on exit</small>
                <div className="pg-plates" aria-hidden="true">{['eg-01','cu-01','lb-01','eg-03','ph-03'].map(code =>
                    <img key={code} src={'/assets/signs/' + code + '.svg'} alt=""/>)}</div>
            </>}
        </div>
        <AuthScreen signedIn={signedIn}/>
    </div>;
}

function Navigation({page, go, demo, count, reviewer, session, logout}) {
    const [expanded, setExpanded] = useState(false);
    const [work, setWork] = useState(false);
    const ref = useRef(null);
    const routes = [['dashboard','Dashboard',LayoutDashboard], ['catalogue','Catalogue',LibraryBig], ['compare','Compare',Columns2], ['findings','Research findings',BookOpenCheck]];
    routes.push(['photo','Photo',Camera]);
    if (demo) routes.push(['atlas','Atlas & timeline',Map], ['graph','Knowledge graph',Network]);
    const account = [['contributions','My contributions',PenLine], ...(reviewer ? [['review','Review queue',CheckCheck]] : []), ['profile','Profile',UserRound]];
    function close() { setExpanded(false); setWork(false); }
    useEffect(() => {
        function outside(event) { if (!ref.current?.contains(event.target)) close(); }
        function escape(event) { if (event.key === 'Escape') close(); }
        document.addEventListener('pointerdown',outside);
        document.addEventListener('keydown',escape);
        return () => { document.removeEventListener('pointerdown',outside); document.removeEventListener('keydown',escape); };
    }, []);
    function link([id,name,Icon]) {
        return <button key={id} aria-current={page===id?'page':undefined} onClick={() => { close(); go(id); }}>
            <Icon size={17}/>{name}{id==='compare' && count > 0 && <b>{count}</b>}
        </button>;
    }
    return <nav ref={ref} className="pg-nav" aria-label="Academic workspace">
        <button className="pg-hamburger" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>{expanded?<X/>:<Menu/>} Menu</button>
        <div className="pg-nav-items" data-open={expanded}>
            {routes.map(link)}
            <div className="pg-account">
                <button className="pg-work" aria-expanded={work} onClick={() => setWork(!work)}>
                    <span aria-hidden="true">{session.profile.displayName.slice(0,1)}</span>My work<ChevronDown size={15}/>
                </button>
                <div className="pg-drop" data-open={work}>
                    {account.map(link)}
                    {!demo && <button onClick={() => { close(); logout(); }}><LogOut size={17}/>Sign out</button>}
                </div>
            </div>
        </div>
    </nav>;
}

function Workspace({session, client, demo, preview, refresh, logout, error, workspaceSwitch, initialReport}) {
    const [page, setPage] = useState(initialReport ? 'findings' : 'dashboard');
    const [selection, setSelection] = useState([]);
    const [opened, setOpened] = useState(null);
    const [filters, setFilters] = useState({});
    const [finding, setFinding] = useState(null);
    const [report, setReport] = useState(initialReport ?? undefined);
    const [attempts,setAttempts] = useState([]);
    const [validation,setValidation] = useState({});
    const main = useRef(null);
    const reviewer = session.roles.some(r => ['ROLE_REVIEWER','ROLE_ADMIN'].includes(r));
    const collection = useCollection(client);
    function go(next, study=null) {
        setOpened(null);
        setFinding(study);
        setPage(next);
        window.scrollTo(0,0);
        main.current?.focus({preventScroll:true});
    }
    function browse(next) {
        if (next) setFilters(next);
        go('catalogue');
    }
    function toggle(record) {
        setSelection(old => old.some(r => r.id === record.id) ? old.filter(r => r.id !== record.id) : old.length < 3 ? [...old,record] : old);
    }
    const common = {client, onOpen:setOpened};
    const records = collection.page?.observations ?? [];
    const compare = {selection, toggle, showCompare:() => go('compare')};
    const draftKey = session.profile.id ?? session.profile.email;
    return <DraftSession key={draftKey}>
        {demo && <div className="pg-banner"><div>
            <strong><FlaskConical size={15}/>Sample workspace</strong><span>Fictional catalogue · Changes reset on exit</span>
            <button onClick={logout}>Exit sample <ArrowUpRight size={15}/></button>
        </div></div>}
        <header className="pg-top"><div><Brand/>{workspaceSwitch}<Navigation {...{page,go,demo,reviewer,session,logout}} count={selection.length}/></div></header>
        <main className="pg-main" ref={main} tabIndex={-1}>
            {preview && !demo && <p className="portal-notice">Read-only development preview with fictional data.</p>}
            {error && <p role="alert" className="error">{error}</p>}
            <Suspense fallback={<p role="status">Opening workspace…</p>}>
                {page==='dashboard' && <Dashboard {...common} {...{collection,demo,reviewer,go,browse}}/>}
                {page==='catalogue' && <Catalogue {...common} {...compare} {...{collection,filters,setFilters}}/>}
                {page==='compare' && <Compare {...common} records={selection} onRemove={toggle} onBrowse={() => browse({})}/>}
                {page==='findings' && <Findings {...{finding,report,setReport}} load={preview?null:client.findings} open={study => go('findings',study)} tryPhoto={() => go('photo')}/>}
                {page==='photo' && <Photo {...{attempts,setAttempts,validation,setValidation,report,setReport}} sampleImage={demo?client.image:null} service={preview?null:client} onOpen={demo?setOpened:null} go={go}/>}
                {page==='atlas' && demo && <Atlas {...common} records={records}/>}
                {page==='graph' && demo && <KnowledgeGraph {...common} records={records}/>}
                {page==='contributions' && <ContributionPages client={client}/>}
                {page==='review' && reviewer && <ContributionPages review client={client}/>}
                {page==='profile' && <Profile {...{session,client,preview,refresh}}/>}
            </Suspense>
            {opened && <Inspector record={opened} client={client} {...compare} close={() => setOpened(null)} openContributions={() => go('contributions')}/>}
        </main>
    </DraftSession>;
}

export default function App({workspaceSwitch, previewClient, demo=false, openDemo, exitDemo, initialReport=null}) {
    const client = previewClient || api;
    const preview = Boolean(previewClient);
    const [session,setSession] = useState(preview && !demo ? null : undefined);
    const [error,setError] = useState('');
    async function refresh(signal) {
        try {
            const next = await client.me(signal);
            if (!signal?.aborted) { setSession(next); setError(''); }
        } catch (e) {
            if (signal?.aborted) return;
            setSession(null);
            setError(e.status===401 ? '' : e.message);
        }
    }
    useEffect(() => {
        if (preview && !demo) return;
        const controller = new AbortController();
        refresh(controller.signal);
        return () => controller.abort();
    }, [client,preview,demo]);
    async function logout() {
        if (demo) return exitDemo();
        try { await client.logout(); setError(''); setSession(null); }
        catch (e) { if (e.status===401) setSession(null); else setError(e.message); }
    }
    return <div className="pg-portal">
        {session ? <Workspace key={session.profile.email} {...{session,client,demo,preview,refresh,logout,error,workspaceSwitch,initialReport}}/> :
            <><header className="pg-top"><div><Brand/>{workspaceSwitch}<span className="pg-brand-caption">Academic collaboration</span></div></header>
                <main className="pg-main">
                    {error && <p role="alert" className="error">{error}</p>}
                    {session===undefined ? <p role="status">Checking account…</p> : <Welcome openDemo={openDemo} signedIn={refresh} preview={preview}/>}
                </main></>}
    </div>;
}
