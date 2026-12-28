export const metricDescriptions = {
    'Top 1': 'How often the first choice was correct.',
    'Equal-object top 1': 'First-choice accuracy with each object given the same weight.',
    'Average precision': 'How well the ranking brings relevant signs to the top.',
    'Parent rate': 'The share of objects with the target ending identified in earlier work.',
    'Trained rate': 'The share of objects matching recurring endings found during training.',
    'Pair AUC': 'How well context separates similar pairs from dissimilar pairs. Unsupported comparisons receive half credit.'
};

export const questions = [
    ['P75', 'Do the KU-RO totals balance?', 'Compare the amounts on each Linear A tablet with the total written beside KU-RO. Test whether a different grouping explains the gap.'],
    ['P76', 'Can a heading help us interpret a Linear A total?', 'Check whether a list starting with KI-RO ends with KU-RO, and whether subtotals account for a larger total.'],
    ['P77', 'Do quantities give clues about goods?', 'Compare the counts used with different signs. Shuffle the quantities to test how much information the numbers carry.'],
    ['P78', 'Do signs near fractions also appear near whole numbers?', 'Use one Linear A transcription to rank signs. Check their neighbours in a second transcription of some of the same material.'],
    ['P79', 'How often do the same Indus signs appear at the end?', 'Count the objects with recurring sign pairs at the end of a recorded sequence. Check whether shuffling gives a similar rate.'],
    ['P80', 'Can recurring patterns predict a missing sign?', 'Hide a sign. Compare predictions based on recurring patterns with guesses based on frequency.'],
    ['P81', 'When does information about an object help?', 'Test the contribution of place, period and material. Check the predictions against objects held back for evaluation.'],
    ['P82', 'Can surrounding text reveal similar roles?', 'Compare pairs that play similar roles in known languages. Measure how often enough context survives to make a comparison.']
].map(([id,title,summary]) => ({id,title,summary}));

const text = value => typeof value === 'string' && value.trim().length > 0 && value.length <= 1500;
const positive = value => Number.isSafeInteger(value) && value > 0 && value < 1e9;
const unit = value => Number.isFinite(value) && value >= 0 && value <= 1;
const fields = (item,keys) => item && keys.every(k => text(item[k]));
const list = (items,valid,limit=100) => Array.isArray(items) && items.length > 0 && items.length <= limit && items.every(valid);

export const outcomes = {positive:'Positive',mixed:'Mixed',negative:'Negative',blocked:'Blocked',context:'Background'};
const topics = ['Vision','Language','Context','Data quality','Sequences','Methods'];
const studyTopic = {P75:'Language',P76:'Language',P77:'Context',P78:'Language',P79:'Sequences',P80:'Sequences',P81:'Context',P82:'Language'};
function validFinding(row) {
    return fields(row,['id','phase','title','category','summary','method','limitation','source','status'])
        && !questions.some(q => q.id===row.id) && topics.includes(row.category) && Object.hasOwn(outcomes,row.status)
        && Array.isArray(row.metrics) && row.metrics.length<=8 && row.metrics.every(metric => fields(metric,['label','value']));
}

function validComparison(row) {
    return fields(row,['dataset','metric','method','control']) && Object.hasOwn(metricDescriptions,row.metric)
        && positive(row.n) && unit(row.score) && unit(row.baseline) && Number.isFinite(row.gain)
        && Math.abs(row.score - row.baseline - row.gain) < 0.00016 && (row.coverage === undefined || unit(row.coverage));
}

function validStudy(study) {
    return fields(study,['id','title','summary','caveat']) && list(study.sources,text)
        && (study.status === 'blocked' ? Array.isArray(study.results) && study.results.length === 0
            : study.status === 'complete' && list(study.results,validComparison));
}

function validCase(item) {
    return fields(item,['id','face','title','site','explanation','interpretation','reference']) && positive(item.written)
        && (item.caution === null || text(item.caution)) && (item.toggle === null || text(item.toggle))
        && list(item.entries, row => row && text(row.label) && positive(row.amount) && typeof row.included === 'boolean' && typeof row.adjustable === 'boolean')
        && Boolean(item.toggle) === item.entries.some(row => row.adjustable);
}

export function validateFindings(data) {
    const {studyReport, studies, kuRoSummary:s, kuRoCases:cases} = data ?? {};
    if (data?.schemaVersion !== 1 || !fields(studyReport,['name','title','checkedOn','status','scope','caveat'])
        || !list(studies,validStudy) || studies.length !== questions.length-1
        || !questions.slice(1).every(q => studies.some(row => row.id === q.id))
        || !fields(s,['date','source','replay','edition']) || !positive(s.checks) || s.checks>100 || !positive(s.tablets)
        || !unit(s.score) || !unit(s.control) || !Array.isArray(s.balanced) || !s.balanced.every(text)
        || s.exact !== s.balanced.length || Math.abs(s.score - s.exact/s.checks) > 0.00005
        || !list(cases,validCase) || s.tablets>cases.length || cases.length + s.exact !== s.checks || new Set(cases.map(row => row.id)).size !== cases.length) {
        throw new Error('Choose a PictoGlyph findings file. Some required fields are missing or the figures are inconsistent.');
    }
    if (data.archive !== undefined && (!list(data.archive,validFinding,400) || new Set(data.archive.map(r => r.id)).size !== data.archive.length))
        throw new Error('The research archive is incomplete or contains duplicate entries.');
    return data;
}

function outcome(row) {
    if (row.status==='blocked') return 'blocked';
    if (row.id==='P75') return 'mixed';
    if (row.results.every(r => r.gain>0)) return 'positive';
    if (row.results.every(r => r.gain<0)) return 'negative';
    return 'mixed';
}

export function archiveIndex(pack) {
    const core = findStudies(pack,'','all').map(row => ({...row,phase:row.id,category:studyTopic[row.id],status:outcome(row)}));
    return [...pack.archive,...core].sort((a,b) => (Number(a.phase.match(/P(\d+)/)?.[1])||0)-(Number(b.phase.match(/P(\d+)/)?.[1])||0));
}

export function matchesFinding(row,query) {
    const term = query.trim().toLowerCase();
    const phase = /^p(\d+)$/.exec(term);
    if (phase) {
        return Array.from(row.phase.matchAll(/P(\d+)(?:[–-]P?(\d+))?/gi))
            .some(([,from,to]) => +from<=+phase[1] && +phase[1]<=+(to||from));
    }
    const extra = row.metrics ? [row.method,row.limitation,row.source,...row.metrics.flatMap(m => [m.label,m.value])]
        : [row.caveat,...(row.id==='P75' ? row.terms : row.results.map(r => r.dataset))];
    return [row.phase,row.category,row.title,row.summary,...extra].join(' ').toLowerCase().includes(term);
}

export function findStudies(pack,query,filter) {
    const search = query.trim().toLowerCase();
    return questions.map(question => {
        if (!pack) return question;
        if (question.id !== 'P75') return pack.studies.find(study => study.id === question.id);
        return {...question, status:'complete', terms:pack.kuRoCases.flatMap(item => [item.face,item.title,...item.entries.map(row => row.label)])};
    }).filter(row => (filter==='all' || row.status===filter) &&
        [row.id,row.title,row.summary,row.caveat,...(row.id==='P75' ? row.terms??[] : row.results?.map(r => r.dataset)??[])].join(' ').toLowerCase().includes(search));
}

export function comparisonText(row) {
    const rate = !['Average precision','Pair AUC'].includes(row.metric);
    const value = n => rate ? (n*100).toFixed(2)+'%' : n.toFixed(4);
    const sign = row.gain < 0 ? '−' : row.gain > 0 ? '+' : '';
    const change = rate ? (Math.abs(row.gain)*100).toFixed(2)+' pp' : Math.abs(row.gain).toFixed(4);
    return {score:value(row.score), baseline:value(row.baseline), difference:sign+change};
}
