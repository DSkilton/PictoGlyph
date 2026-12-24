import {valueText} from './fields.js';

export function metadata(row, field) {
    const direct = {script:row.scriptName || row.scriptKey, language:row.languageName, symbol_identity:row.symbolCode};
    if (direct[field]) return direct[field];
    return row.metadataAssertions?.find(a => a.field === field && a.value != null && ['SOURCE_RECORDED','VERIFIED'].includes(a.status))?.value ?? null;
}

export function titleOf(row) {
    return valueText(metadata(row,'title') ?? row.symbolCode ?? ('Observation #' + row.sourceObservationId));
}

export function groupByField(rows, field) {
    const counts = new Map();
    for (const row of rows) {
        const raw = metadata(row,field);
        if (raw == null) continue;
        const key = valueText(raw);
        counts.set(key,(counts.get(key) || 0) + 1);
    }
    return [...counts.entries()].sort(([a,n],[b,m]) => m - n || a.localeCompare(b));
}

export function matches(row, filters) {
    if (filters.scriptKey && row.scriptKey !== filters.scriptKey) return false;
    if (filters.images && !row.hasImage) return false;
    if (filters.missingField && metadata(row, filters.missingField) != null) return false;
    for (const field of ['script','language','site','region','material','object_type']) {
        if (filters[field] && valueText(metadata(row,field)) !== filters[field]) return false;
    }
    if (filters.from || filters.to) {
        const from = metadata(row,'date_from'), to = metadata(row,'date_to');
        if (!Number.isInteger(from) || !Number.isInteger(to) || (filters.from && to < +filters.from) || (filters.to && from > +filters.to)) return false;
    }
    const text = filters.query?.trim().toLowerCase();
    if (!text) return true;
    const fields = [titleOf(row), row.symbolCode, '#' + row.sourceObservationId, row.scriptKey, row.scriptName, row.languageName, row.sourceCitation,
        ...['site','region','material','object_type'].map(field => metadata(row,field))];
    return fields.some(value => value != null && String(value).toLowerCase().includes(text));
}

export function joinPage(previous, result) {
    if (previous && previous.releaseId !== result.releaseId) throw new Error('This page belongs to another release. Reload the catalogue.');
    return {...result, observations:[...(previous?.observations || []), ...result.observations]};
}
