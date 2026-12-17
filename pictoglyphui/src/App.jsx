import React, {useEffect, useState} from 'react';
import ResearchPages from './ResearchPages.jsx';
import {api, cropUrl, matchesFilter, pageSize, scriptName, statusName} from './api.js';

function useResource(load, dependencies) {
    const [state, setState] = useState({loading: true});
    useEffect(() => {
        const controller = new AbortController();
        setState({loading: true});
        load(controller.signal).then(data => { if (!controller.signal.aborted) setState({data}); }).catch(error => { if (!controller.signal.aborted) setState({error: error.message}); });
        return () => controller.abort();
    }, dependencies);
    return state;
}

function Message({state, children}) {
    if (state.loading) return <p className="muted" role="status">Loading…</p>;
    if (state.error) return <p className="error" role="alert">{state.error}</p>;
    return children(state.data);
}

function Crop({id, revision, large = false}) {
    const [failed, setFailed] = useState(false);
    return <div className={large ? 'crop large' : 'crop'}>{failed ? <span className="muted">Crop unavailable</span> : <img src={cropUrl(id, revision)} alt={`Sign crop ${id}, revision ${revision}`} loading={large ? 'eager' : 'lazy'} onError={() => setFailed(true)} />}</div>;
}

function Assertions({items}) {
    if (!items?.length) return <p className="muted">No recorded assertions.</p>;
    return <div className="assertions">{items.map((item, index) => <article key={index}><div className="row spread"><strong>{item.field}</strong><span className="muted">{statusName(item.status)}</span></div><p>{typeof item.value === 'object' ? JSON.stringify(item.value) : String(item.value ?? 'Not recorded')}</p><small>{item.scope} · {item.evidence}</small></article>)}</div>;
}

function Similarity({observation, scripts, profiles, open}) {
    const [profile, setProfile] = useState(profiles[0]?.profileKey || '');
    const state = useResource(signal => profile ? api.similar(observation.id, observation.revision, profile, signal) : Promise.resolve(null), [observation.id, observation.revision, profile]);
    if (!profiles.length) return <p className="muted">No stored embedding for this revision.</p>;
    return <><div className="row spread"><h2>Similar signs</h2><span className="muted">Visual similarity only</span></div>{profiles.length > 1 && <label>Embedding profile <select value={profile} onChange={e => setProfile(e.target.value)}>{profiles.map(p => <option key={p.profileKey} value={p.profileKey}>{p.profileKey}</option>)}</select></label>}<Message state={state}>{result => result && <><p className="muted">{result.compared} compared · {result.uniqueMatches} unique matches</p><div className="matches">{result.matches.map((match, rank) => <button className="match" key={`${match.observationId}:${match.revision}`} onClick={() => open(match.observationId)} aria-label={`Open observation ${match.observationId}`}><Crop id={match.observationId} revision={match.revision} /><span><strong>#{match.observationId}</strong><small>{scriptName(scripts, match.scriptId)}</small><small>{match.sourceId}</small></span><span className="score">{match.cosine.toFixed(4)}<small>cosine</small></span></button>)}</div>{!result.matches.length && <p className="muted">No other compatible embeddings.</p>}<p className="muted">{result.interpretation}</p></>}</Message></>;
}

function ObservationDetail({observation, scripts, open}) {
    const context = useResource(signal => api.context(observation.imageAssetId, signal), [observation.imageAssetId]);
    const history = useResource(signal => api.history(observation.id, signal), [observation.id]);
    const embeddings = useResource(signal => api.embeddings(observation.id, observation.revision, signal), [observation.id, observation.revision]);
    return <div className="detail-grid"><section><div className="row spread"><h2>Observation #{observation.id}</h2><span className="muted">Revision {observation.revision}</span></div><p>{scriptName(scripts, observation.scriptId)} · {statusName(observation.status)}</p><Crop key={`${observation.id}:${observation.revision}`} id={observation.id} revision={observation.revision} large /><p className="muted">{observation.geometry.width} × {observation.geometry.height} px · Source {observation.sourceWidth} × {observation.sourceHeight} px</p><dl><dt>Reviewer</dt><dd>{observation.reviewer || 'Not recorded'}</dd><dt>Language</dt><dd>{observation.languageId == null ? 'Not assigned' : `ID ${observation.languageId}`}</dd><dt>Sign identity</dt><dd>{observation.symbolIdentityId == null ? 'Not assigned' : `ID ${observation.symbolIdentityId}`}</dd><dt>Training approval</dt><dd>{observation.trainingApproved ? 'Approved' : 'Not approved'}</dd></dl><p>{observation.evidence}</p><details><summary>Metadata assertions</summary><Assertions items={observation.metadataAssertions} /></details><details><summary>Source and provenance</summary><Message state={context}>{source => <><dl><dt>Source</dt><dd>{source.sourceId}</dd><dt>Record</dt><dd>{source.recordKey}</dd><dt>Rights statement</dt><dd>{source.rightsStatement || 'Not recorded'}</dd><dt>Source location</dt><dd>{source.sourceUrl}</dd><dt>Source SHA-256</dt><dd className="hash">{source.sourceSha256}</dd><dt>Crop SHA-256</dt><dd className="hash">{observation.cropSha256}</dd></dl><h3>Suggested source assertions</h3><Assertions items={source.suggestedAssertions} /></>}</Message></details><details><summary>Revision history</summary><Message state={history}>{rows => rows.map(row => <article className="revision" key={row.revision}><strong>Revision {row.revision} · {statusName(row.status)}</strong><p className="muted">{row.createdAt} · {row.reviewer}</p><p>{row.evidence}</p></article>)}</Message></details><details><summary>Embedding details</summary><Message state={embeddings}>{rows => rows.length ? rows.map(row => <article className="revision" key={row.profileKey}><strong>{row.dimension} dimensions</strong><p className="hash">{row.profileKey}</p><p className="muted">{row.createdAt}</p></article>) : <p className="muted">No embedding stored.</p>}</Message></details></section><section><Message state={embeddings}>{rows => <Similarity observation={observation} scripts={scripts} profiles={rows} open={open} />}</Message></section></div>;
}

function Observations() {
    const [generation, setGeneration] = useState(0);
    const [rows, setRows] = useState([]), [scripts, setScripts] = useState([]), [selected, setSelected] = useState(null), [script, setScript] = useState(''), [query, setQuery] = useState('');
    const [busy, setBusy] = useState(true), [error, setError] = useState(''), [more, setMore] = useState(false);
    useEffect(() => {
        const controller = new AbortController();
        setBusy(true); setError(''); setRows([]); setSelected(null);
        Promise.all([api.list(0, controller.signal), api.scripts(controller.signal)]).then(([page, registry]) => {
            if (controller.signal.aborted) return;
            setRows(page); setScripts(registry); setMore(page.length === pageSize); setSelected(page[0]?.id ?? null); setBusy(false);
        }).catch(e => { if (!controller.signal.aborted) { setError(e.message); setBusy(false); } });
        return () => controller.abort();
    }, [generation]);
    async function loadMore() {
        if (busy || !more) return;
        setBusy(true); setError('');
        try { const page = await api.list(rows.at(-1).id); setRows(old => [...old, ...page]); setMore(page.length === pageSize); }
        catch (e) { setError(e.message); } finally { setBusy(false); }
    }
    const detail = useResource(signal => selected == null ? Promise.resolve(null) : api.observation(selected, signal), [selected, generation]);
    const visible = rows.filter(row => matchesFilter(row, script, query));
    return <><header><h1>Observations</h1><button disabled={busy} onClick={() => setGeneration(value => value + 1)}>Refresh</button></header><main><div className="intro"><p>Browse reviewed signs, inspect their source evidence and compare visual embeddings.</p><span className="muted">Local research · read only</span></div>{error && <p className="error" role="alert">{error}</p>}<div className="layout"><section className="library"><div className="row spread"><h2>Observations</h2><span className="muted">{rows.length} loaded</span></div><div className="filters"><label>Script<select value={script} onChange={e => setScript(e.target.value)}><option value="">All scripts</option>{scripts.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}</select></label><label>Observation ID<input value={query} onChange={e => setQuery(e.target.value)} placeholder="e.g. 13" /></label></div><p className="muted">{visible.length} shown · filters apply to loaded observations</p><div className="library-list">{visible.map(row => <button className="library-item" aria-pressed={selected === row.id} key={row.id} onClick={() => setSelected(row.id)}><Crop id={row.id} revision={row.revision} /><span><strong>#{row.id} · {scriptName(scripts, row.scriptId)}</strong><small>{statusName(row.status)}</small></span></button>)}</div>{busy && <p className="muted" role="status">Loading…</p>}{!busy && !visible.length && <p className="muted">No observations match.</p>}{more && <button disabled={busy} onClick={loadMore}>Load more</button>}</section><Message state={detail}>{row => row ? <ObservationDetail key={`${row.id}:${row.revision}`} observation={row} scripts={scripts} open={setSelected} /> : <section><p className="muted">Select an observation to inspect its evidence.</p></section>}</Message></div></main></>;
}

export default function App() {
    const route=window.location.pathname.replace(/\/$/, '') || '/';
    return ['/library','/processing'].includes(route) ? <ResearchPages route={route}/> : <Observations/>;
}
