import {readFileSync} from 'node:fs';

export const previewPath = '/__preview/sign-review';

export const previewScript = `
const previewImage = shape => 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360"><rect width="640" height="360" fill="#eee5d1"/><g fill="none" stroke="#514b3b" stroke-width="9" stroke-linecap="round" stroke-linejoin="round">' + shape + '</g><text x="24" y="336" fill="#514b3b" font-size="18" font-family="sans-serif">Synthetic geometry exercise — not an ancient inscription</text></svg>');
const previewRows = [
    {record_id:'preview-1', collection:'Synthetic sign exercises', width:640, height:360, review_image:previewImage('<path d="M160 70 L250 220 L340 70 M250 220 V280 M210 280 H290"/>'), source:'Illustrative shapes only'},
    {record_id:'preview-2', collection:'Synthetic sign exercises', width:640, height:360, review_image:previewImage('<path d="M100 90 H220 V250 H100 Z M100 145 H220 M100 195 H220 M350 90 L460 250 L510 90"/>'), source:'Illustrative shapes only'}
];
const previewReviews = new Map();
let previewVersion = 0;
async function previewRequest(path, options = {}) {
    const result = (data, code = 200) => ({ok:code === 200, status:code, json:async () => data});
    if (path === '/api/state' && !options.method) return result({rows:previewRows, reviews:[...previewReviews.values()], manifestSha256:'preview-only', version:String(previewVersion)});
    if (path !== '/api/review' || options.method !== 'POST') return result({error:'Preview request not supported'}, 404);
    let payload;
    try {payload=JSON.parse(options.body);} catch {return result({error:'Invalid preview request'},400);}
    if (payload?.manifestSha256 !== 'preview-only' || payload.version !== String(previewVersion)) return result({error:'Stale preview state'},409);
    const item = payload.review;
    const row = previewRows.find(r => r.record_id === item?.recordId);
    const g = item?.geometry;
    if (!row || !['SINGLE_SIGN','MULTIPLE_SIGNS','IRRELEVANT','UNCERTAIN'].includes(item.decision) || !item.reviewer?.trim() || !g || !['x','y','width','height'].every(k=>Number.isInteger(g[k])) || g.x<0 || g.y<0 || g.width<1 || g.height<1 || g.x+g.width>row.width || g.y+g.height>row.height) return result({error:'Invalid preview review'},400);
    previewReviews.set(item.recordId, structuredClone(item));
    return result({version:String(++previewVersion), count:previewReviews.size});
}
`;

export function buildSignReviewPreview(template) {
    const edits = [
        ['<script>', '<script>' + previewScript],
        ["fetch('/api/state')", "previewRequest('/api/state')"],
        ["fetch('/api/review',", "previewRequest('/api/review',"],
        ["next.src='/'+r.review_image", "next.src=r.review_image"],
        ['<a id="export" href="/reviews.json" download="reviews.json">Export JSON</a>', '<strong>Preview only · no real records</strong>'],
        ['Save &amp; next writes to disk before advancing.', 'Save &amp; next stores a practice decision in memory before advancing. Nothing is written to disk.'],
        ['Saving to disk…', 'Saving practice decision…'],
        ['Previous review saved to disk.', 'Previous practice review saved in memory.'],
        ['Saved to reviews.json · ', 'Saved in preview memory · ']
    ];
    for (const [before, after] of edits) {
        if (!template.includes(before)) throw new Error('Sign review template changed: ' + before);
        template = template.replace(before, after);
    }
    return template;
}

export function signReviewPreviewPlugin() {
    return {
        name: 'local-sign-review-preview',
        configureServer(server) {
            server.middlewares.use((req, res, next) => {
                if (req.url !== previewPath) return next();
                if (req.method !== 'GET' || !/^(127\.0\.0\.1|localhost):3000$/.test(req.headers.host || '')) {
                    res.statusCode = 403;
                    return res.end('Local preview only');
                }
                const template = readFileSync(new URL('../pictoglyphml/experiments/pg_review_workspace.html', import.meta.url), 'utf8');
                const html = buildSignReviewPreview(template);
                res.setHeader('Content-Type', 'text/html; charset=utf-8');
                res.setHeader('Cache-Control', 'no-store');
                res.setHeader('X-Content-Type-Options', 'nosniff');
                res.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; frame-ancestors 'self'; form-action 'none'");
                return res.end(html);
            });
        }
    };
}
