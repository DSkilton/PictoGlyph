const base = '/api/observations';
export const pageSize = 50;
export const revisionPath = (id, revision) => `${base}/${id}/revisions/${revision}`;
export const cropUrl = (id, revision) => `${revisionPath(id, revision)}/crop`;

export async function readJson(path, signal) {
    const response = await fetch(path, {signal, cache: 'no-store'});
    if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.error || `Request failed (HTTP ${response.status})`);
    }
    return response.json();
}

export const api = {
    list: (afterId = 0, signal) => readJson(`${base}?afterId=${afterId}&limit=${pageSize}`, signal),
    scripts: signal => readJson(`${base}/scripts`, signal),
    observation: (id, signal) => readJson(`${base}/${id}`, signal),
    history: (id, signal) => readJson(`${base}/${id}/revisions`, signal),
    context: (asset, signal) => readJson(`${base}/assets/${asset}/context`, signal),
    embeddings: (id, revision, signal) => readJson(`${revisionPath(id, revision)}/embeddings`, signal),
    similar: (id, revision, profile, signal) => readJson(`${revisionPath(id, revision)}/similar?${new URLSearchParams({profileKey: profile, limit: '10'})}`, signal)
};

export const scriptName = (scripts, id) => scripts.find(script => script.id === id)?.name || (id == null ? 'Unassigned script' : `Script ${id}`);
export const statusName = status => String(status || 'Unknown').toLowerCase().replaceAll('_', ' ');
export const matchesFilter = (row, script, query) => (!script || String(row.scriptId) === script) && (!query.trim() || String(row.id) === query.trim().replace(/^#/, ''));
