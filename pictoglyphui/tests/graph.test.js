import test from 'node:test';
import assert from 'node:assert/strict';
import {connections} from '../collaboration/src/graphModel.js';

const a = {id: 1, scriptKey: 'linear-b', scriptName: 'Linear B', languageName: 'Greek', site: 'Pylos', material: null};
const b = {id: 2, scriptKey: 'linear-b', scriptName: 'Linear B', languageName: 'Greek', site: 'Knossos', material: 'clay'};
const c = {id: 3, scriptKey: 'other', scriptName: 'Linear B', languageName: null, site: 'Pylos', material: 'clay'};
const records = [a, b, c];

test('links follow the specific field, exclude the focus record and omit unknown values', () => {
    const links = connections(records, a);
    assert.deepEqual(links.map(l => [l.field, l.matches.map(r => r.id)]), [
        ['script', [2]], ['site', [3]], ['language', [2]]
    ]);
    assert.equal(links[0].value, 'Linear B');
    assert.deepEqual(connections([], null), []);
});

test('evidence stays with the matching value and unknown assertions are excluded', () => {
    const assertion = {field: 'material', value: 'clay', status: 'SOURCE_RECORDED', evidence: 'Example 1'};
    const focus = {...b, metadataAssertions: [assertion]};
    const unknown = {...c, id: 4, metadataAssertions: [{...assertion, status: 'UNKNOWN'}]};
    const all = [focus, c, unknown];
    const material = connections(all, focus).find(l => l.field === 'material');
    assert.equal(material.assertion, assertion);
    assert.deepEqual(material.matches, [c]);
    assert.equal(connections(all, unknown).some(l => l.field === 'material'), false);
});
