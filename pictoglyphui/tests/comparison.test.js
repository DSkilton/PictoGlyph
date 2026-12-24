import test from 'node:test';
import assert from 'node:assert/strict';
import {comparisonRows, changeView, initialView} from '../collaboration/src/comparison.js';

test('comparison preserves all assertions, unknowns, missing fields and evidence status', () => {
    const shared = {scriptName: 'Linear B', symbolCode: 'A'};
    const a = {field: 'material', value: 'Clay', status: 'VERIFIED'};
    const b = {...a, value: 'Wood'};
    const rows = comparisonRows([
        {...shared, metadataAssertions: [a, b, {field: 'site', value: null, status: 'UNKNOWN'}]},
        {...shared, metadataAssertions: [b, a]}
    ]);
    const get = field => rows.find(row => row.field === field);
    assert.deepEqual(rows.filter(row => row.different).map(row => row.field), ['site']);
    assert.equal(get('site').cells[0][0].text, 'Unknown');
    assert.deepEqual(get('site').cells[1], []);
    assert.deepEqual(get('material').cells[0].map(entry => entry.text), ['Clay', 'Wood']);
    const changed = comparisonRows([{metadataAssertions: [a]}, {metadataAssertions: [{...a, status: 'DISPUTED'}]}]);
    assert.ok(changed.find(row => row.field === 'material').different);
});

test('year values retain the correct era in all three columns', () => {
    const records = [-312, 0, 113].map(value => ({metadataAssertions: [{field: 'date_from', value}]}));
    const row = comparisonRows(records).find(row => row.field === 'date_from');
    assert.deepEqual(row.cells.map(cell => cell[0].text), ['312 BCE', '0', '113 CE']);
});

test('independent views pan, rotate, bound zoom, and reset without mutating their starting values', () => {
    const view = changeView(initialView, {dx: 24, dy: -18});
    assert.deepEqual(view, {x: 24, y: -18, zoom: 100, rotation: 0});
    assert.equal(changeView(view, {zoom: -500}).zoom, 50);
    assert.equal(changeView(view, {zoom: 800}).zoom, 400);
    assert.equal(changeView(view, 'rotate').rotation, 90);
    assert.deepEqual(Array(4).fill('rotate').reduce(changeView, view), view);
    assert.deepEqual(changeView(view, 'reset'), {x: 0, y: 0, zoom: 100, rotation: 0});
});
