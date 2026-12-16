import React from 'react';

const defaultValue = value => value == null ? 'Not recorded' : typeof value === 'object' ? JSON.stringify(value) : String(value);

export default function EvidenceAssertions({items, label = String, statusLabel = String, valueText = defaultValue, emptyMessage = 'No recorded assertions.'}) {
    if (!items?.length) return <p className="muted">{emptyMessage}</p>;
    return <div className="assertions">{items.map((item, index) => <article key={index}>
        <div className="row spread"><strong>{label(item.field)}</strong><span className="muted">{statusLabel(item.status)}</span></div>
        <p>{valueText(item.value)}</p>
        <small>{[item.scope, item.evidence].filter(Boolean).join(' · ')}</small>
    </article>)}</div>;
}
