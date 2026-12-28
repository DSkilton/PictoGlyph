import test from 'node:test';
import assert from 'node:assert/strict';
import {findStudies,validateFindings,comparisonText} from '../collaboration/src/findingsModel.js';
import {evaluateKuRo,formatQuarters} from '../collaboration/src/ledger.js';
import {examplePack} from './findingsFixture.js';

test('exact fractional arithmetic and a reversible grouping preserve the recorded validation result', () => {
    const data = validateFindings(examplePack());
    const original = structuredClone(data);
    const [item,readOnly] = data.kuRoCases;
    assert.equal(formatQuarters(evaluateKuRo(item).gap),'1½');
    assert.equal(formatQuarters(evaluateKuRo(item,true).gap),'¼');
    assert.equal(formatQuarters(evaluateKuRo(readOnly,true).gap),'−1¾');
    assert.deepEqual(evaluateKuRo(readOnly,true),evaluateKuRo(readOnly));
    assert.deepEqual(original,data);
    assert.throws(() => formatQuarters(1.2),TypeError);
});

test('separating a set of repeated entries removes them together without losing the other entries', () => {
    const item = examplePack().kuRoCases[0];
    item.entries[1].included = true;
    item.entries.push({...item.entries[1]});
    assert.equal(evaluateKuRo(item).gap,-4);
    assert.equal(evaluateKuRo(item,true).gap,6);
    assert.deepEqual(evaluateKuRo(item,true).entries.map(e => e.included),[true,false,false]);
});

test('missing reports show methods only and blocked studies have no invented result', () => {
    const data = examplePack();
    assert.equal(findStudies(null,'','all').length,8);
    assert.equal(findStudies(null,'','all').some(row => row.results),false);
    assert.deepEqual(findStudies(data,'','blocked').map(row => row.id),['P76']);
    assert.deepEqual(findStudies(data,' SAMPLE b ','all').map(row => row.id),['P75']);
    assert.equal(findStudies(data,'not present','all').length,0);
    assert.equal(findStudies(data,'','complete').length,7);
});

test('the reader rejects incomplete or inconsistent reports before showing any imported text', () => {
    for (const edit of [
        d => d.schemaVersion++,
        d => d.kuRoCases[0].entries[0].amount = 1.25,
        d => d.kuRoCases[0].entries[0].label = {},
        d => d.kuRoCases[0].toggle = null,
        d => d.kuRoSummary.exact++,
        d => d.studies[1].results[0].gain = 0.8,
        d => d.studies[1].results[0].coverage = 1.1,
        d => d.studies[1].results[0].metric = 'unrecognised',
        d => d.studies[1].id = 'P76',
        d => d.studies[1].status = 'blocked',
        d => d.studies.pop()
    ]) {
        const data=examplePack();
        edit(data);
        assert.throws(() => validateFindings(data),/inconsistent/);
    }
    assert.throws(() => validateFindings(null),/inconsistent/);
});

test('rates use percentage points and preserve reported rounding, AUC stays on its own scale', () => {
    const result=examplePack().studies[1].results[0];
    assert.deepEqual(comparisonText(result),{score:'20.00%',baseline:'40.00%',difference:'−20.00 pp'});
    assert.equal(comparisonText({...result,gain:-0.1999}).difference,'−19.99 pp');
    assert.equal(comparisonText({...result,metric:'Pair AUC',gain:0.03}).difference,'+0.0300');
});
