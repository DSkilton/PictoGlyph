const byId = id => document.getElementById(id);
const endpoint = 'http://127.0.0.1:8002';
let token = '', after = 0, generation = 0;
const status = message => { byId('status').textContent = message; };
function node(tag, value, parent) { const element = document.createElement(tag); if (value !== undefined) element.textContent = value; if (parent) parent.append(element); return element; }
async function request(path, options = {}) {
    const response = await fetch(endpoint + path, {...options, headers: {'X-Review-Token': token, ...(options.body ? {'Content-Type':'application/json'} : {})}});
    if (!response.ok) throw new Error(`Request failed (${response.status}): ${await response.text()}`);
    return response;
}
function field(form, title, tag = 'input') { const label = node('label', title, form); return node(tag, undefined, label); }
async function crop(row, article, current) {
    try { const response = await request(`/crop/${row.id}`); const blob = await response.blob(); if (current !== generation || !article.isConnected) return; const img = node('img', undefined, article); img.alt = `Training crop ${row.sample_id}`; const url = URL.createObjectURL(blob); img.onload = img.onerror = () => URL.revokeObjectURL(url); img.src = url; }
    catch (error) { if (current === generation) node('p', error.message, article); }
}
function renderReview(row, parent, current) {
    const article = node('article', undefined, parent);
    node('h3', `Sample ${row.sample_id}`, article);
    node('p', `Recorded label: ${row.expected} · Model prediction: ${row.predicted}`, article);
    node('p', `Raw softmax score: ${(row.score*100).toFixed(1)}% (not calibrated)`, article);
    node('small', `Run ${row.run_id} · Crop SHA-256 ${row.crop_hash}`, article);
    const imageArea = node('div', undefined, article); crop(row, imageArea, current);
    const form = node('form', undefined, article);
    const reviewer = field(form,'Reviewer'); reviewer.required = true;
    const decision = field(form,'Decision','select');
    for (const [value, text] of [['confirm_label','Confirm original label'],['correct_label','Correct original label'],['ambiguous','Ambiguous / insufficient evidence'],['segmentation_issue','Segmentation issue']]) { const option = node('option',text,decision); option.value = value; }
    const corrected = field(form,'Corrected sign identity'); corrected.parentElement.hidden = true;
    decision.onchange = () => { corrected.parentElement.hidden = decision.value !== 'correct_label'; corrected.required = !corrected.parentElement.hidden; };
    const evidence = field(form,'Evidence / distinguishing features','textarea'); evidence.required = true;
    const submit = node('button','Record review',form);
    form.onsubmit = async event => { event.preventDefault(); submit.disabled = true; try { const response = await request(`/review/${row.id}`, {method:'POST',body:JSON.stringify({reviewer:reviewer.value,decision:decision.value,corrected_label:decision.value==='correct_label'?corrected.value:null,evidence:evidence.value})}); const result = await response.json(); article.remove(); status(`Review ${result.review_id} recorded. No retraining started.`); } catch(error) { status(error.message); submit.disabled = false; } };
}
async function queue(current) {
    const response = await request(`/queue?after=${after}`); const rows = await response.json(); if (current !== generation) return;
    const root = byId('queue'); root.replaceChildren(); rows.forEach(row => renderReview(row,root,current));
    if (!rows.length) node('p','No more pending training errors.',root);
    if (rows.length) after = rows.at(-1).id; byId('more').hidden = rows.length < 30;
}
async function runs(current) {
    const response = await request('/runs'); const rows = await response.json(); if(current !== generation)return;
    const root = byId('runs'); root.replaceChildren();
    if(!rows.length) node('p','No completed runs recorded.',root);
    for(const row of rows) { const article = node('article',undefined,root); node('h3',row.configuration.architecture || 'Model run',article); node('small',row.id,article); node('p',`Best validation objective: ${row.metrics.objective.toFixed(4)} · Epoch ${row.metrics.best_epoch}`,article); const details=node('details',undefined,article); node('summary','Configuration and results',details); node('pre',JSON.stringify(row,null,2),details); }
}
byId('connect').onsubmit = async event => { event.preventDefault(); token=byId('token').value; byId('token').value=''; after=0; const current=++generation; byId('queue').replaceChildren(); byId('runs').replaceChildren(); byId('edges').replaceChildren(); byId('graph').disabled=true; byId('more').hidden=true; try { await Promise.all([queue(current),runs(current)]); if(current===generation){status('Connected to local learning service.');byId('graph').disabled=false;} } catch(error) { if(current===generation)status(error.message); } };
byId('more').onclick = () => queue(generation).catch(error=>status(error.message));
byId('graph').onclick = async () => { try { const rows=await (await request('/graph')).json(); const root=byId('edges');root.replaceChildren(); rows.forEach(edge=>node('p',`${edge.source} → ${edge.relation} → ${edge.target}`,root)); if(!rows.length)node('p','No relationships recorded.',root); }catch(error){status(error.message);} };
