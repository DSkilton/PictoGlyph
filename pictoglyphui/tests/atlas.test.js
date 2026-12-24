import test from 'node:test';
import assert from 'node:assert/strict';
import {bySite, camera, dates, extent, height, histogram, overlaps, positionMarkers, project, width} from '../collaboration/src/atlasModel.js';
import {sampleRecords} from '../collaboration/src/sampleRecords.js';

test('the atlas covers every sample and keeps repeated sites together', () => {
    const sites = bySite(sampleRecords);
    assert.equal(sites.length, new Set(sampleRecords.map(r => r.site)).size);
    assert.equal(sites.reduce((total, site) => total + site.count, 0), sampleRecords.length);
    for (const record of sampleRecords) {
        const {x, y} = project(record);
        const site = sites.find(marker => marker.name === record.site);
        assert.ok(x > 0 && x < width && y > 0 && y < height);
        assert.equal(x, site.x);
        assert.equal(y, site.y);
    }
});

test('BCE filtering retains intervals touching either end and excludes disjoint records', () => {
    const interval = {dateFrom: -1600, dateTo: -1450};
    assert.equal(dates(interval), '1600–1450 BCE');
    assert.equal(overlaps(interval, -1450, -1400), true);
    assert.equal(overlaps(interval, -1700, -1600), true);
    assert.equal(overlaps(interval, -1570, -1520), true);
    assert.equal(overlaps(interval, -1400, -1300), false);
    assert.equal(overlaps(interval, -1900, -1650), false);
    const records = [interval, {dateFrom: -1420, dateTo: -1400}];
    assert.deepEqual(extent(records), [-1600, -1400]);
    assert.deepEqual(histogram(records, extent(records)).map(bin => bin.count), [1, 2]);
});

test('nearby sites have separate targets at desktop and phone widths', () => {
    const sites = bySite(sampleRecords);
    for (const scale of [1.1, 2.6]) {
        const markers = positionMarkers(sites, camera(), scale);
        assert.equal(markers.length, sites.length);
        for (const [i, a] of markers.entries()) {
            for (const b of markers.slice(i + 1)) {
                assert.ok(Math.hypot(a.cx - b.cx, a.cy - b.cy) > 36 * scale, a.name + ' and ' + b.name);
            }
        }
    }
});

test('panning stays in the regional extent and hides offscreen map targets', () => {
    assert.deepEqual(camera(-900, 800), camera());
    const view = camera(-500, height + 10, 2);
    assert.deepEqual(view, {x: width / 4, y: height * 3 / 4, zoom: 2});
    const sites = bySite(sampleRecords);
    const markers = positionMarkers(sites, view, 1);
    assert.ok(markers.length < sites.length);
    assert.ok(markers.every(m => m.x <= width / 2 && m.y >= height / 2));
});
