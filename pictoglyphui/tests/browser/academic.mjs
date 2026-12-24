import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import {chromium} from 'playwright';
import {sampleRecords} from '../../collaboration/src/sampleRecords.js';

const dist = new URL('../../dist-collaboration/',import.meta.url);
const nginx = readFileSync(new URL('../../collaboration/nginx.conf',import.meta.url),'utf8');
const policy = nginx.match(/Content-Security-Policy "([^"]+)"/)[1];

async function withPortal(api,run) {
    const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
    try {
        const page = await browser.newPage({viewport:{width:1360,height:960}});
        const issues = [];
        const calls = [];
        page.setDefaultTimeout(5000);
        page.on('pageerror',error => issues.push(error.message));
        page.on('console',event => {
            if (event.type()==='error' && !event.text().includes('401')) issues.push(event.text());
        });
        await page.route('**/*',route => {
            const url = new URL(route.request().url());
            if (url.origin !== 'https://portal.invalid') {
                issues.push('External request to ' + url.origin);
                return route.abort();
            }
            if (url.pathname.startsWith('/api/')) {
                calls.push(url);
                return route.fulfill(api(url));
            }
            const file = new URL(url.pathname==='/'?'index.html':url.pathname.slice(1),dist);
            return route.fulfill({body:readFileSync(file),headers:{'Content-Security-Policy':policy},
                contentType:({html:'text/html',css:'text/css',js:'text/javascript',woff2:'font/woff2',svg:'image/svg+xml'})[file.pathname.split('.').pop()]});
        });
        await page.goto('https://portal.invalid/');
        const button = name => page.getByRole('button',{name,exact:true});
        await run(page,button,calls);
        assert.deepEqual(issues,[]);
    } finally { await browser.close(); }
}

function guest(url) {
    if (url.pathname==='/api/auth/me') return {status:401,json:{}};
    if (url.pathname==='/api/auth/capabilities') return {json:{registrationMode:'disabled'}};
    return {status:404,json:{}};
}

test('explore the sample on desktop and mobile without calling a live endpoint', async () => {
    await withPortal(guest,async (page,button,calls) => {
        await button('Explore interactive sample').click();
        await page.locator('.pg-gallery').waitFor();
        const before = calls.length;
        await page.locator('.pg-bars button').filter({hasText:'Linear B'}).click();
        assert.equal(await page.locator('.pg-sign').count(),5);
        await button('Reset').click();
        await page.getByLabel('Search observations').fill('Thebes');
        assert.equal(await page.locator('.pg-sign').count(),3);
        await button('Reset').click();
        await button('Compare Falcon').click();
        await button('Compare Deer').click();
        await button('Compare Scarab').click();
        assert.ok(await button('Compare Owl').isDisabled());
        await page.locator('.pg-tray .portal-primary').click();
        await button('Overlay').click();
        assert.equal(await page.locator('.pg-stage image').count(),2);
        await button('Zoom in').click();
        await button('Rotate clockwise').click();
        assert.match(await page.locator('output').textContent(),/125%.*90/);
        await page.getByLabel('Show differences only').check();
        await button('Atlas & timeline').click();
        await page.getByLabel('Filter by site').selectOption('Thebes');
        assert.equal(await page.locator('.atlas-list button').count(),3);
        await page.getByLabel('Start year').press('End');
        await page.getByText('No observations match',{exact:false}).waitFor();
        await button('Reset filters').click();
        await page.setViewportSize({width:360,height:800});
        await page.waitForSelector('.atlas-marker');
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),360);
        await button('Menu').click();
        await button('Knowledge graph').click();
        await page.locator('.kg-match').first().click();
        await button('Back').click();
        await button('Open observation').click();
        await button('Enlarge image').click();
        await button('Close enlarged image').click();
        await button('Close observation').click();
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),360);
        assert.equal(calls.length,before);
    });
});

test('draft text survives navigation, review is explicit and exit clears the session',async () => {
    await withPortal(guest,async (page,button,calls) => {
        await button('Explore interactive sample').click();
        await page.locator('.pg-gallery').waitFor();
        const before = calls.length;
        const suggest = async () => {
            await page.locator('.pg-specimen').first().click();
            await button('Suggest metadata').click();
        };
        await suggest();
        await page.getByLabel('Proposed value').fill('Sandstone');
        await button('Close observation').click();
        await button('Catalogue').click();
        await suggest();
        assert.equal(await page.getByLabel('Proposed value').inputValue(),'Sandstone');
        await page.getByLabel('Rationale').fill('Practice note');
        await page.getByLabel('Publication or source citation').fill('Practice register');
        await button('Save draft').click();
        await button('Open my contributions').click();
        await page.getByText('Sandstone').waitFor();
        await button('Submit for review').last().click();
        await page.getByText('SUBMITTED').waitFor();
        await button('My work').click();
        await button('Review queue').click();
        await page.getByLabel('Reasoning').fill('Sample decision');
        assert.equal(await page.getByRole('combobox',{name:'Decision'}).inputValue(),'');
        assert.ok(await button('Record review').isDisabled());
        await page.getByRole('combobox',{name:'Decision'}).selectOption('CHANGES_REQUESTED');
        await button('Record review').click();
        await page.getByText('No contributions to display.').waitFor();
        assert.equal(calls.length,before);
        await button('Exit sample').click();
        await button('Explore interactive sample').click();
        await button('My work').click();
        await button('My contributions').click();
        await page.locator('.portal-contribution').first().waitFor();
        assert.equal(await page.locator('.portal-contribution').count(),1);
    });
});

test('signed-in mode preserves pagination, release, role restrictions and source filters',async () => {
    const source = sampleRecords.slice(0,3).map(r=>({...r,releaseId:19,hasImage:false}));
    await withPortal(url => {
        const path = url.pathname;
        if (path==='/api/auth/me') return {json:{profile:{displayName:'Reader',email:'test@example.invalid'},roles:['ROLE_RESEARCHER']}};
        if (path==='/api/contributions/mine') return {json:{contributions:[]}};
        if (path!=='/api/catalogue/observations') return {status:404,json:{}};
        const {afterId,script,missingField} = Object.fromEntries(url.searchParams);
        const rows = source.filter(r=>(!script || r.scriptKey===script) && (!missingField || !r.material) && r.id > +(afterId||0));
        return {json:{releaseId:19,observations:rows.slice(0,2),nextAfterId:rows.length>2 ? 2 : null}};
    },async (page,button,calls) => {
        await button('Browse catalogue').click();
        await button('Load more').waitFor();
        assert.equal(await button('Knowledge graph').count(),0);
        assert.equal(await button('Atlas & timeline').count(),0);
        await page.getByLabel('Missing or unverified').selectOption('material');
        await page.locator('.pg-specimen').filter({hasText:'Star'}).waitFor();
        assert.equal(await page.locator('.pg-sign').count(),2);
        assert.ok(calls.some(u => u.searchParams.get('missingField')==='material' && u.searchParams.get('releaseId')==='19'));
        await button('Reset').click();
        await button('Filters').click();
        await page.getByLabel('Search all pages by script key').fill('cuneiform');
        await button('Apply key').click();
        await page.locator('.pg-specimen').filter({hasText:'Star'}).waitFor();
        assert.equal(await page.locator('.pg-sign').count(),1);
        assert.ok(calls.some(u => u.searchParams.get('script')==='cuneiform'));
        await button('Reset').click();
        await button('Load more').click();
        await page.locator('.pg-sign').nth(2).waitFor();
        assert.ok(calls.some(u => u.searchParams.get('afterId')==='2' && u.searchParams.get('releaseId')==='19'));
        assert.ok(!calls.some(u => u.pathname.includes('reviews')));
        await page.locator('.pg-specimen').first().click();
        await page.locator('dialog[open] .pg-no-image').waitFor();
    });
});
