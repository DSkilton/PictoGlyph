import React, {useState} from 'react';
import {BookMarked, Info, RotateCcw, TriangleAlert} from 'lucide-react';
import {evaluateKuRo, formatQuarters as amount} from './ledger.js';

function Ledger({item,entries}) {
    return <section className="rf-ledger">
        <h3>{item.face} entries</h3>
        <p>{item.site} · Normalised transcription</p>
        <table>
            <thead><tr><th scope="col">Entry</th><th scope="col">Grouping</th><th scope="col">Amount</th></tr></thead>
            <tbody>{entries.map((entry,index) => <tr key={index} data-adjustable={entry.adjustable}>
                <th scope="row">{entry.label}</th>
                <td>{entry.included?'Counted':'Excluded'}</td><td>{amount(entry.amount)}</td>
            </tr>)}</tbody>
        </table>
        <div className="row spread"><b>KU-RO · Written total</b><strong>{amount(item.written)}</strong></div>
    </section>;
}

function Balance({result,original}) {
    const {gap,counted,written} = result;
    const scale = Math.max(original.counted,written,counted);
    const length = n => (100*n/scale)+'%';
    const difference = gap>0 ? 'Shortfall' : gap<0 ? 'Excess' : 'Difference';
    return <>
        <div className="rf-values">
            <div>Counted<strong>{amount(counted)}</strong></div>
            <div>Written<strong>{amount(written)}</strong></div>
            <div>{difference}<strong>{amount(Math.abs(gap))}</strong></div>
        </div>
        <svg className="rf-quantity" height="42" width="100%" aria-hidden="true">
            <defs><pattern id="rf-hatch" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)">
                <rect width="7" height="7" fill="#f9e7cc"/><rect width="2" height="7" fill="#c3924e"/>
            </pattern></defs>
            <rect width="100%" height="24" rx="4" fill="#f1f4f2"/>
            <rect width={length(Math.min(counted,written))} height="24" fill="#14695f"/>
            <rect x={length(Math.min(counted,written))} width={length(Math.abs(gap))} height="24" fill="url(#rf-hatch)"/>
            <rect y="31" width={length(written)} height="8" rx="2" fill="#788f9a"/>
        </svg>
        <div className="rf-key"><span>In common</span><span>{difference}</span><span>Written total</span></div>
        <p className="rf-outcome" role="status">
            {gap===0 ? 'The two amounts agree.' : 'The counted sum is '+amount(Math.abs(gap))+(gap>0?' below':' above')+' the written total.'}
            {result.alternative && ' The original gap was '+amount(Math.abs(original.gap))+'.'}
        </p>
    </>;
}

function Tablet({item}) {
    const [alternative,setAlternative] = useState(false);
    const original = evaluateKuRo(item);
    const result = evaluateKuRo(item,alternative);
    return <>
        <h2>{item.title}</h2><p className="rf-lede">{item.explanation}</p>
        <div className="rf-case">
            <section className="rf-test">
                <div className="row spread"><h3>{item.toggle?'Test the grouping':'Check the total'}</h3>
                    <span className="rf-status">{alternative?'Alternative':'Original'}</span></div>
                <Balance result={result} original={original}/>
                {item.toggle && <label className="rf-toggle">
                    <input type="checkbox" checked={alternative} onChange={e => setAlternative(e.target.checked)}/>
                    {item.toggle}
                </label>}
                {(alternative || !item.toggle) && <p className="rf-reading">{item.interpretation}</p>}
                {item.caution && <div className="rf-caveat"><TriangleAlert size={17}/><span>{item.caution}</span></div>}
                {alternative ? <button className="pg-link" onClick={() => setAlternative(false)}><RotateCcw size={16}/>Restore original grouping</button> :
                    item.toggle && <p className="rf-foot">Try the alternative above. Highlighted entries show which quantities would change.</p>}
            </section>
            <Ledger item={item} entries={result.entries}/>
        </div>
        {item.reference && <div className="rf-reference"><BookMarked size={17}/><span>{item.reference}</span></div>}
    </>;
}

export function PracticeLedger() {
    const item = {
        id:'practice', face:'Practice', title:'Do the KU-RO totals balance?', site:'Fictional example',
        explanation:'The list shows two amounts and a third after a divider. Include the last amount to see how the remaining gap changes.',
        interpretation:'The new grouping is closer. That alone does not tell us whether the last amount belongs to this list.',
        toggle:'Include the amount after the divider', written:40,
        entries:[{label:'Line A',amount:16,included:true},{label:'Line B',amount:8,included:true},
            {label:'Line C',amount:12,included:false,adjustable:true}]
    };
    return <><div className="rf-eyebrow">P75 · Fictional practice example</div><Tablet item={item}/></>;
}

export default function KuRoStudy({pack,query}) {
    const {kuRoCases:cases, kuRoSummary:summary, studyReport} = pack;
    const [item,setItem] = useState(() => cases.find(row => [row.face,...row.entries.map(entry => entry.label)]
        .some(text => text.toLowerCase().includes(query.trim().toLowerCase()))) ?? cases[0]);
    return <>
        <div className="rf-eyebrow">P75 · Linear A · KU-RO totals</div>
        <div role="group" className="rf-tabs" aria-label="Choose a tablet face">
            {cases.map(row => <button key={row.id} aria-pressed={row.id===item.id} onClick={() => setItem(row)}>{row.face}</button>)}
        </div>
        <Tablet key={item.id} item={item}/>
        <section className="rf-original">
            <Info size={21}/>
            <div><h3>Original study · {summary.exact} of {summary.checks} checks balanced</h3>
                <p>{summary.balanced.join(' and ')} matched exactly. The other {cases.length} checks span {summary.tablets} tablets. Trying another grouping changes this view only.</p>
                <p>The study tested whether KU-RO marks a total. A closer sum cannot establish a translation.</p>
            </div>
        </section>
        <details className="rf-sources">
            <summary>Sources and study notes</summary>
            <p>{summary.source} · {summary.date}. {summary.edition}</p>
            <p>{summary.replay} · P75. Exact sums occurred in {(summary.score*100).toFixed(2)}% of checks, compared with {(summary.control*100).toFixed(2)}% for permuted quantities.</p>
            <p>{studyReport.caveat}</p>
        </details>
    </>;
}
