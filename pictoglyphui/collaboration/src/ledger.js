export function evaluateKuRo(item, alternative = false) {
    const enabled = Boolean(alternative && item.toggle);
    const entries = item.entries.map(row => ({...row, included: enabled && row.adjustable ? !row.included : row.included}));
    const counted = entries.reduce((sum, row) => row.included ? sum + row.amount : sum, 0);
    return {counted, written: item.written, gap: item.written - counted, entries, alternative: enabled};
}

export function formatQuarters(value, signed = false) {
    if (!Number.isSafeInteger(value)) throw new TypeError('Expected an integer count of quarters');
    if (value === 0) return '0';
    const absolute = Math.abs(value);
    const sign = value < 0 ? '−' : signed ? '+' : '';
    return sign + (Math.floor(absolute / 4) || '') + ['', '¼', '½', '¾'][absolute % 4];
}
