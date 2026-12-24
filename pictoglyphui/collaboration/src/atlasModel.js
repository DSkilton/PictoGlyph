export const width = 968;
export const height = 598;

export function project({lat, lon}) {
    return {x: (lon - 13) * 22, y: (43 - lat) * 26};
}

export function camera(x = width / 2, y = height / 2, zoom = 1) {
    const halfWidth = width / (2 * zoom);
    const halfHeight = height / (2 * zoom);
    return {
        x: Math.max(halfWidth, Math.min(width - halfWidth, x)),
        y: Math.max(halfHeight, Math.min(height - halfHeight, y)),
        zoom
    };
}

export function bySite(records) {
    const sites = new Map();
    for (const record of records) {
        if (!sites.has(record.site)) sites.set(record.site, {...project(record), name: record.site, count: 0});
        sites.get(record.site).count++;
    }
    return Array.from(sites.values()).sort((a, b) => a.name.localeCompare(b.name));
}

export function year(value) {
    return Math.abs(value) + (value < 0 ? ' BCE' : ' CE');
}

export function dates({dateFrom, dateTo}) {
    if (dateFrom === dateTo) return year(dateFrom);
    const start = Math.sign(dateFrom) === Math.sign(dateTo) ? Math.abs(dateFrom) : year(dateFrom);
    return start + '–' + year(dateTo);
}

export function extent(records) {
    const start = Math.floor(Math.min(...records.map(r => r.dateFrom)) / 100) * 100;
    const end = Math.ceil(Math.max(...records.map(r => r.dateTo)) / 100) * 100;
    return [start, Math.max(end, start + 100)];
}

export function overlaps({dateFrom, dateTo}, start, end) {
    return dateTo >= start && dateFrom <= end;
}

export function histogram(records, [first, last]) {
    return Array.from({length: (last - first) / 100}, (_, i) => {
        const start = first + i * 100;
        const end = start + 100 === last ? last : start + 99;
        const count = records.filter(r => overlaps(r, start, end)).length;
        return {start, end, count};
    });
}

export function positionMarkers(sites, view, size) {
    const halfWidth = width / (2 * view.zoom);
    const halfHeight = height / (2 * view.zoom);
    const visible = sites.filter(site => Math.abs(site.x - view.x) <= halfWidth && Math.abs(site.y - view.y) <= halfHeight);
    const markers = visible.map(site => ({...site, cx: site.x, cy: site.y}));
    const clamp = (point, middle, limit) => middle + Math.min(limit - 18 * size, Math.max(18 * size - limit, point - middle));
    for (let pass = 0; pass < 16; pass++) {
        for (const [i, a] of markers.entries()) {
            for (const b of markers.slice(i + 1)) {
                const overlap = 39 * size - Math.hypot(a.cx - b.cx, a.cy - b.cy);
                if (overlap <= 0) continue;
                const angle = Math.atan2(a.y - b.y, a.x - b.x);
                const shiftX = Math.cos(angle) * overlap / 2;
                const shiftY = Math.sin(angle) * overlap / 2;
                a.cx += shiftX;
                a.cy += shiftY;
                b.cx -= shiftX;
                b.cy -= shiftY;
            }
            a.cx = clamp(a.cx, view.x, halfWidth);
            a.cy = clamp(a.cy, view.y, halfHeight);
        }
    }
    return markers;
}
