import {label, valueText} from './fields.js';

const columns = {
    script: r => r.scriptName || r.scriptKey,
    language: r => r.languageName,
    symbol_identity: r => r.symbolCode
};

function formatValue(field, value) {
    if (value == null) return 'Unknown';
    if (['date_from', 'date_to'].includes(field) && Number.isInteger(value) && value !== 0) {
        return Math.abs(value) + (value < 0 ? ' BCE' : ' CE');
    }
    return valueText(value);
}

function observationFields(record) {
    const values = new Map();
    for (const [field, getValue] of Object.entries(columns)) {
        const value = getValue(record);
        if (value) values.set(field, [{text: value}]);
    }
    for (const assertion of record.metadataAssertions ?? []) {
        const {field, value, status, scope} = assertion;
        const entries = values.get(field) ?? [];
        const text = formatValue(field, value);
        if (entries[0]?.text === text && entries[0].status == null) entries.shift();
        entries.push({text, status, scope});
        values.set(field, entries);
    }
    return values;
}

export function comparisonRows(records) {
    const observations = records.map(observationFields);
    const fields = new Set([...Object.keys(columns), ...observations.flatMap(map => [...map.keys()])]);
    return [...fields].map(field => {
        const cells = observations.map(map => map.get(field) ?? []);
        const signatures = cells.map(entries => JSON.stringify(entries.map(entry => JSON.stringify(entry)).sort()));
        return {field, name: label(field), cells, different: new Set(signatures).size > 1};
    });
}

export const initialView = {zoom: 100, rotation: 0, x: 0, y: 0};

function clamp(value, bound) {
    return Math.max(-bound, Math.min(value, bound));
}

export function changeView(view, action) {
    if (action === 'reset') return initialView;
    if (action === 'rotate') return {...view, rotation: (view.rotation + 90) % 360};
    const zoom = Math.min(400, Math.max(50, view.zoom + (action.zoom || 0)));
    const x = clamp(view.x + (action.dx || 0), 300 * zoom / 100);
    const y = clamp(view.y + (action.dy || 0), 180 * zoom / 100);
    return {...view, x, y, zoom};
}
