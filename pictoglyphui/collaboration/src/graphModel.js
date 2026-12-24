const relationships = [
    {field: 'script', label: 'Script', read: r => r.scriptKey || r.scriptName, display: r => r.scriptName || r.scriptKey},
    {field: 'site', label: 'Site', read: r => r.site},
    {field: 'language', label: 'Language', read: r => r.languageName},
    {field: 'region', label: 'Region', read: r => r.region},
    {field: 'material', label: 'Material', read: r => r.material}
];

function knownValue(record, {field, read}) {
    const value = read(record);
    const assertion = record.metadataAssertions?.find(item => item.field === field);
    return typeof value === 'string' && value.trim() && assertion?.status !== 'UNKNOWN' ? value : null;
}

export function connections(records, focus) {
    if (!focus) return [];
    return relationships.flatMap(relationship => {
        const {field, label, display} = relationship;
        const value = knownValue(focus, relationship);
        if (value == null) return [];
        const assertion = focus.metadataAssertions?.find(item => item.field === field && item.value === value);
        const matches = records.filter(record => record.id !== focus.id && knownValue(record, relationship) === value);
        return [{field, label, value: display?.(focus) ?? value, assertion, matches}];
    });
}
