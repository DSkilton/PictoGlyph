import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import {chromium} from 'playwright';
import {sampleRecords} from '../../collaboration/src/sampleRecords.js';
import {examplePack} from '../findingsFixture.js';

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
                return route.fulfill(api(url,route.request()));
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

test('research reports open locally, keep the original ledger and clear on sample exit',async () => {
    await withPortal(guest,async (page,button,calls) => {
        await button('Explore interactive sample').click();
        await page.locator('.pg-gallery').waitFor();
        const before=calls.length;
        await page.locator('.pg-study-link').click();
        await page.locator('.rf-feature').click();
        await page.getByText('P75 · Fictional practice example').waitFor();
        await page.getByRole('checkbox').check();
        await button('All research findings').click();
        const upload = data => page.getByLabel('Open findings file').setInputFiles({
            name:'fixture.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(data))
        });
        await upload({});
        await page.getByRole('alert').waitFor();
        await upload(examplePack());
        await page.locator('.rf-tally').waitFor();
        await page.getByLabel('Search findings').fill('Sample B');
        await page.locator('.rf-feature').click();
        assert.equal(await button('Sample B').getAttribute('aria-pressed'),'true');
        assert.equal(await page.getByRole('checkbox').count(),0);
        await button('Sample A').click();
        await page.getByRole('checkbox').press('Space');
        assert.match(await page.locator('.rf-outcome').innerText(),/¼ below/);
        await button('Sample B').click();
        await button('Sample A').click();
        assert.equal(await page.getByRole('checkbox').isChecked(),false);
        await button('All research findings').click();
        assert.equal(await page.getByLabel('Search findings').inputValue(),'Sample B');
        await page.getByLabel('Search findings').fill('');
        await page.getByLabel('Study status').selectOption('blocked');
        assert.equal(await page.locator('.rf-list button').count(),1);
        await page.locator('.rf-list button').click();
        assert.equal(await page.locator('.rf-comparison').count(),0);
        await button('Dashboard').click();
        await page.setViewportSize({width:320,height:700});
        await button('Menu').click();
        await button('Research findings').click();
        await page.locator('.rf-list button').filter({hasText:'P77'}).click();
        await page.getByText('−20.00 pp').waitFor();
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),320);
        assert.equal(calls.length,before);
        await button('Exit sample').click();
        await button('Explore interactive sample').click();
        await page.locator('.pg-study-link').click();
        await page.locator('.rf-feature').click();
        await page.getByText('P75 · Fictional practice example').waitFor();
    });
});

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
        if (path==='/api/catalogue/findings') return {status:204};
        if (path!=='/api/catalogue/observations') return {status:404,json:{}};
        const {afterId,script,missingField} = Object.fromEntries(url.searchParams);
        const rows = source.filter(r=>(!script || r.scriptKey===script) && (!missingField || !r.material) && r.id > +(afterId||0));
        return {json:{releaseId:19,observations:rows.slice(0,2),nextAfterId:rows.length>2 ? 2 : null}};
    },async (page,button,calls) => {
        await button('Browse catalogue').click();
        await button('Load more').waitFor();
        await button('Research findings').click();
        await page.getByLabel('Open findings file').waitFor();
        await button('Catalogue').click();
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

test('a local illustration and selected image never leave the sample',async()=>{
    await withPortal(guest,async(page,button,calls)=>{
        await button('Explore interactive sample').click();
        await page.locator('.pg-gallery').waitFor();
        const before=calls.length;
        await button('Photo').click();
        await button('Falcon').click();
        const image = await page.locator('canvas').evaluate(el=>el.toDataURL());
        await button('Compare on this device').click();
        await page.locator('.photo-results').waitFor();
        assert.match(await page.locator('.photo-results button').first().innerText(),/Falcon/);
        await button('Open sample record').click();
        await button('Close observation').click();
        await button('Discard image').click();
        await page.setViewportSize({width:360,height:740});
        await page.getByLabel('Choose an image').setInputFiles({name:'sign.png',mimeType:'image/png',buffer:Buffer.from(image.split(',')[1],'base64')});
        await button('Rotate').click();
        await button('Reset crop').click();
        await button('Compare on this device').click();
        await page.locator('.photo-results').waitFor();
        assert.match(await page.locator('.photo-results button').first().innerText(),/Falcon/);
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),360);
        assert.equal(calls.length,before);
    });
});

test('the approved archive opens automatically and inference requires a deliberate crop confirmation',async()=>{
    const data=examplePack();
    data.archive=[{id:'trial',phase:'Trial',category:'Vision',title:'A negative comparison',status:'negative',
        summary:'The control did better.',method:'Compare examples.',limitation:'Small set.',source:'Test only',metrics:[]}];
    const model={ready:true,model:'GlyphCNN',version:'1',script:'Hiragana',classes:3};
    let upload;
    await withPortal((url,req)=>{
        if(url.pathname==='/api/auth/me')return {json:{profile:{displayName:'Reader',email:'test@example.invalid'},roles:['ROLE_RESEARCHER']}};
        if(url.pathname==='/api/contributions/mine')return {json:{contributions:[]}};
        if(url.pathname==='/api/catalogue/observations')return {json:{observations:[],releaseId:1}};
        if(url.pathname==='/api/catalogue/findings')return {json:data};
        if(url.pathname==='/api/catalogue/recogniser')return {json:model};
        if(url.pathname==='/api/auth/csrf')return {json:{headerName:'X-CSRF-TOKEN',token:'test'}};
        if(url.pathname==='/api/catalogue/recognise'){
            upload=req;
            return {json:{...model,candidates:[{label:'A',score:0.7},{label:'B',score:0.2},{label:'C',score:0.1}]}};
        }
        return {status:404,json:{}};
    },async (page,button,calls)=>{
        await button('Research findings').click();
        await page.getByLabel('Search findings').fill('negative');
        await page.locator('.rf-archive button').first().click();
        await page.getByRole('heading',{name:'A negative comparison'}).waitFor();
        await button('Photo').click();
        const encoded=await page.evaluate(()=>{
            const canvas=document.createElement('canvas');
            canvas.width=800;canvas.height=500;
            const ctx=canvas.getContext('2d');
            ctx.fillStyle='white';ctx.fillRect(0,0,800,500);
            ctx.fillStyle='black';ctx.fillRect(250,200,90,100);
            return canvas.toDataURL().split(',')[1];
        });
        await page.getByLabel('Take a photo').setInputFiles({name:'original.png',mimeType:'image/png',buffer:Buffer.from(encoded,'base64')});
        await page.locator('.photo-method').filter({hasText:'Hiragana'}).click();
        assert.ok(await button('Send crop for analysis').isDisabled());
        await page.getByRole('checkbox').check();
        await button('Rotate').click();
        assert.ok(await button('Send crop for analysis').isDisabled());
        assert.equal(upload,undefined);
        await page.getByRole('checkbox').check();
        await button('Send crop for analysis').click();
        await page.locator('.photo-results').waitFor();
        assert.equal(await page.locator('.photo-results button').count(),3);
        assert.equal(upload.headers()['content-type'],'image/jpeg');
        assert.equal(upload.headers()['x-csrf-token'],'test');
        assert.ok(upload.postDataBuffer().length<=220*1024);
        assert.equal(upload.postDataBuffer().readUInt16BE(0),0xffd8);
        assert.equal(calls.filter(url=>url.pathname==='/api/catalogue/recognise').length,1);
    });
});

function photoServices(report,model,uploads) {
    return (url,req)=>{
        const path=url.pathname;
        if(path==='/api/auth/me')return {json:{profile:{displayName:'Reader',email:'reader@example.invalid'},roles:['ROLE_RESEARCHER']}};
        if(path==='/api/contributions/mine')return {json:{contributions:[]}};
        if(path==='/api/catalogue/observations')return {json:{observations:[],releaseId:1}};
        if(path==='/api/catalogue/findings')return {json:report};
        if(path==='/api/catalogue/recogniser')return {json:model};
        if(path==='/api/auth/csrf')return {json:{headerName:'X-CSRF-TOKEN',token:'test'}};
        if(path==='/api/catalogue/recognise'){
            uploads.push(req);
            return {json:{...model,candidates:[{label:'A',score:.6},{label:'B',score:.2},{label:'C',score:.1}]}};
        }
        return {status:404,json:{}};
    };
}

async function samplePNG(page) {
    return page.evaluate(()=>{
        const canvas=document.createElement('canvas');
        canvas.width=220;canvas.height=110;
        const ctx=canvas.getContext('2d');
        ctx.fillStyle='white';ctx.fillRect(0,0,220,110);
        ctx.fillStyle='black';ctx.fillRect(50,10,15,90);ctx.fillRect(165,10,15,90);
        return canvas.toDataURL().split(',')[1];
    });
}

const labModel={ready:true,script:'Hiragana',model:'GlyphCNN',classes:4,labels:['A','B','C','D'],version:'0123456789abcdef'};

test('mobile camera log requires confirmation after changes and links the exact export',async()=>{
    const data=examplePack();
    data.archive=[{id:'vision',phase:'Development',category:'Vision',title:'Evaluate the classifier',status:'positive',
        summary:'Development sample.',method:'Recognise signs.',limitation:'No phone study.',source:'Fixture',metrics:[],
        export:{format:'pictoglyph-glyphcnn-rgb64-v1',modelSha256:labModel.version+'1'.repeat(48)}}];
    const uploads=[];
    await withPortal(photoServices(data,labModel,uploads),async(page,button)=>{
        await button('Open Photo Lab').click();
        await button('See the evidence').waitFor();
        await page.setViewportSize({width:320,height:730});
        const image=await samplePNG(page);
        await page.getByLabel('Take a photo').setInputFiles({name:'private.png',mimeType:'image/png',buffer:Buffer.from(image,'base64')});
        await page.locator('.photo-method').filter({hasText:'Hiragana'}).click();
        const consent=page.getByRole('checkbox');
        await consent.check();
        await button('Fit sign').click();
        assert.equal(await consent.isChecked(),false);
        assert.equal(await page.getByLabel('Zoom').inputValue(),'50');
        await consent.check();
        await page.getByLabel(/Expected sign/).selectOption('B');
        assert.equal(await consent.isChecked(),false);
        await consent.check();
        await button('Send crop for analysis').click();
        await page.locator('.photo-truth').waitFor();
        assert.match(await page.locator('.photo-truth').innerText(),/Rank 2/);
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),320);
        await button('Photo log (1)').click();
        const [download]=await Promise.all([page.waitForEvent('download'),button('Save photo log').click()]);
        const log=readFileSync(await download.path(),'utf8');
        assert.equal(JSON.parse(log).attempts[0].rank,2);
        assert.doesNotMatch(log,/private.png|data:image|iVBOR/);
        await button('See the evidence').click();
        await page.locator('.rf-case').waitFor();
        await button('Open Photo Lab').click();
        await button('Photo log (1)').click();
        await button('Clear log').click();
        await button('Clear all attempts').click();
        await button('Photo log').waitFor();
        assert.equal(uploads.length,1);
    });
});

test('paired validation sends only approved crops and saved results load in the sample without API calls',async()=>{
    const uploads=[];
    let saved;
    await withPortal(photoServices(examplePack(),labModel,uploads),async(page,button)=>{
        await button('Photo').click();
        await page.getByText('Hiragana · 4 classes',{exact:true}).waitFor();
        await button('Validation').click();
        const image=await samplePNG(page);
        const pack={format:'pictoglyph-validation-v1',version:labModel.version,samples:[{key:'ffffffffffffffff',label:'B',image}]};
        await page.getByLabel('Open validation file').setInputFiles({name:'samples.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(pack))});
        await button('Try a manuscript').click();
        assert.equal(await button('Send crop for analysis').isDisabled(),true);
        assert.equal(uploads.length,0);
        await button('Validation').click();
        assert.equal(await button('Check 1 image').isDisabled(),true);
        await page.getByRole('checkbox').check();
        await button('Check 1 image').click();
        await button('Save results').waitFor({timeout:15000});
        assert.equal(uploads.length,2);
        assert.notDeepEqual(uploads[0].postDataBuffer(),uploads[1].postDataBuffer());
        for(const req of uploads){
            assert.equal(req.headers()['content-type'],'image/jpeg');
            assert.equal(req.headers()['x-csrf-token'],'test');
            assert.equal(req.postDataBuffer().readUInt16BE(0),0xffd8);
        }
        const [file]=await Promise.all([page.waitForEvent('download'),button('Save results').click()]);
        saved=readFileSync(await file.path(),'utf8');
        assert.equal(JSON.parse(saved).centre.topThree,1);
        assert.doesNotMatch(saved,/iVBOR|samples.json|data:image/);
        await page.setViewportSize({width:360,height:740});
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),360);
        await button('Inspect crop').click();
        await page.getByRole('checkbox').check();
        await button('Send crop for analysis').click();
        await page.locator('.photo-truth').waitFor();
        await button('Photo log').click();
        await page.getByText(/No attempts yet/).waitFor();
        assert.equal(uploads.length,3);
    });
    await withPortal(guest,async(page,button,calls)=>{
        await button('Explore interactive sample').click();
        const before=calls.length;
        await button('Photo').click();
        await button('Validation').click();
        await page.getByLabel('Open validation file').setInputFiles({name:'results.json',mimeType:'application/json',buffer:Buffer.from(saved)});
        await page.getByText('Imported comparison').waitFor();
        assert.equal(await button('Try a manuscript').count(),0);
        assert.equal(calls.length,before);
    });
});
