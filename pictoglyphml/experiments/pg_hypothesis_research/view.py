"""Offline graph and score viewer. All catalogue strings are treated as text."""
import json
from html import escape

from .graph import FOLLOWUP

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>PictoGlyph · Evidence explorer · P75–P82</title>
<style>
:root{--ink:#143734;--green:#12624f;--muted:#516763;--line:#d1dcd6;--light:#ecf4ef;--red:#983d25}
*{box-sizing:border-box}body{margin:0;background:#f6f6f0;color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main,header>div{max-width:1160px;margin:auto;padding:26px 18px}header{background:#103b37;color:white}
h1{font:normal clamp(2rem,5vw,3.2rem)/1.1 Georgia,serif;margin:10px 0}h2,h3{line-height:1.2;margin:12px 0}
h2{letter-spacing:-.03em}h3{font-size:1.05rem}p{margin:8px 0 14px}header small,.eyebrow{letter-spacing:.11em;font-size:.76rem;font-weight:700;text-transform:uppercase;color:#abdeca}
.eyebrow{color:var(--green)}a{color:var(--green);text-underline-offset:3px}nav{display:flex;gap:16px;font-weight:650;flex-wrap:wrap;margin-bottom:20px}
section{background:white;border:1px solid var(--line);border-radius:14px;margin:0 0 20px;padding:20px;overflow-wrap:anywhere}
.minor,small{font-size:.88rem;color:var(--muted)}.filters{display:flex;align-items:end;flex-wrap:wrap;gap:10px;margin:16px 0}label{display:grid;gap:4px;font-size:.83rem;font-weight:650;max-width:100%}
input,button,select{border-radius:8px;border:1px solid #90aba1;color:var(--ink);padding:9px;background:#fff;font:inherit;max-width:100%}
button,summary{cursor:pointer}button:hover,button.active{background:var(--green);color:white}
.layout{display:grid;grid-template-columns:minmax(0,30%) minmax(0,1fr);gap:20px}
#list{max-height:640px;overflow:auto;padding:3px}#list button{display:block;text-align:left;width:100%;font-size:.86rem;margin-bottom:6px;overflow-wrap:anywhere}
#list span{display:block;font-size:.8rem;margin-top:3px}#panel{min-width:0}
#panel>article{padding:14px;border-radius:10px;background:var(--light);text-align:center}
#panel h3{font-size:1.22rem}#panel button{margin:2px;font-size:.83rem;padding:6px 10px}
.fork{height:18px;border-left:2px solid #adc3b9;margin-left:50%}
.branches{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;position:relative;padding-top:12px}
.branches:before{content:"";height:10px;position:absolute;left:16%;right:16%;top:0;border:2px solid #adc3b9;border-bottom:none;border-radius:6px 6px 0 0}
.branches button{padding:6px!important;background:#edf4ed;border-color:var(--line)}.branches b{display:block;font-size:1.3rem}
.branches button:nth-child(2){background:#fbede5;color:var(--red)}.branches button:nth-child(3){background:#f5f2ed}
.branches button:is(:hover,.active){outline:2px solid var(--green);color:var(--ink)}
.record{border-top:1px solid var(--line);padding:12px 0}.record p{margin:6px 0}.challenges,.BLOCKED_DATA,.UNPAIRED{color:var(--red)}.supports,.COMPLETE{color:var(--green)}.tag{font-weight:750;font-size:.84rem}
details{border-top:1px solid var(--line);padding:12px 0}summary{font-weight:700}
details>div,.scroll{overflow:auto;max-height:520px}table{border-collapse:separate;border-spacing:0;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums;overflow-wrap:normal}
th,td{text-align:left;padding:8px;border-bottom:1px solid var(--line)}thead th{white-space:nowrap;background:var(--light);position:sticky;top:0}
tbody tr:hover{background:#f7f9f4}aside{border-left:4px solid #65a48d;padding:10px 14px;background:#f2f7f5;margin:12px 0}
@media(max-width:720px){.layout{grid-template-columns:1fr}#list{max-height:165px}main,header>div{padding:16px 10px}section{padding:12px}.branches{gap:2px}#panel button{font-size:.77rem}.filters{gap:6px}nav{font-size:.88rem}input{width:100%}}
</style></head><body><header><div><small>PictoGlyph · P75–P82 · Development</small><h1>Evidence for sign hypotheses</h1>"""
EXPLORER = """
<nav><a href="#graph">Evidence graph</a><a href="#scores">Comparisons</a><a href="#audit">Audit and sources</a></nav>
<section id="graph"><div class="eyebrow">Explore a hypothesis</div><h2>Which objects support it?</h2>
<p>Choose a claim, then follow an object to see where its evidence is reused. The assessment counts validation objects once per claim and run. The three buttons count observations. Select one to filter the evidence. Several observations may share an object.</p>
<div class="filters"><label>Run<select id="arm"><option>full</option><option>selected-17</option><option>selected-42</option><option>selected-73</option></select></label>
<label>Study<select id="phase"><option value="">All phases</option></select></label>
<label>Find a sign or object<input id="search" placeholder="KU-RO, m058, HT 122…" type="search"></label>
<button id="reset">Reset</button></div>
<div class="layout"><div><div id="n" class="minor"></div><div id="list"></div></div>
<div id="panel" aria-live="polite"></div></div>
<noscript>Enable JavaScript for the interactive graph. All score tables are available below.</noscript>
</section>"""

SCRIPT = """
const data=JSON.parse(document.getElementById('payload').textContent);
const el=id=>document.getElementById(id);
function add(parent,tag,label,cls){
 const n=document.createElement(tag);
 if(cls)n.className=cls;
 n.textContent=label;
 parent.append(n);
 return n;
}
function button(parent,label,fn,active){
 const n=add(parent,"button",label,active?"active":"");
 n.onclick=fn;
 return n;
}
const norm=s=>s.toLowerCase().replaceAll("–","-");
for(const phase in data.next)el("phase").append(new Option(phase,phase));
let current="",filter="",parentKey="",partition="validation";
function resetClaim(id){
 current=id;
 filter="";parentKey="";
 const held=data.cases.some(x=>x.arm===el('arm').value&&x.claim_id===id&&x.split==="validation");
 partition=held?"validation":"train";
}
function draw(){
 const arm=el('arm').value,phase=el('phase').value,q=norm(el("search").value.trim());
 const objects=data.cases.filter(x=>x.arm===arm);
 const found=new Set(objects.filter(x=>norm([x.subject,x.corpus,x.claim,...x.groups].join(" ")).includes(q)).map(x=>x.claim_id));
 const list=data.claims.filter(x=>x.arm===arm&&(!phase||x.phase===phase)&&found.has(x.id));
 const host=el('list'),p=el('panel');
 host.replaceChildren();p.replaceChildren();
 el("n").textContent=list.length+(list.length===1?" hypothesis":" hypotheses");
 if(!list.length){add(p,"p","No matching evidence in this run. Try another phase or clear the search.");return}
 if(!list.some(x=>x.id===current))resetClaim(list[0].id);
 for(const x of list){
  const btn=button(host,x.phase+" · "+x.subject,()=>{resetClaim(x.id);draw()},current===x.id);
  add(btn,'span',x.claim);
 }
 const item=list.find(x=>x.id===current);
 const cases=objects.filter(x=>x.claim_id===current);
 const hits=new Set(cases.flatMap(x=>x.groups).filter(g=>q&&norm(g).includes(q)));
 if(hits.size===1&&!parentKey&&filter===""&&partition===cases.find(x=>x.groups.includes([...hits][0])).split){
  const g=[...hits][0];
  cases.sort((x,y)=>Number(y.groups.includes(g))-Number(x.groups.includes(g)));
 }
 const box=add(p,"article","");
 add(box,"div",item.corpus+" · "+item.phase,"eyebrow");
 add(box,"h3",item.subject);
 add(box,"div",item.claim);
 add(box,"p",item.confidence+" · "+item.validation_objects+(item.validation_objects===1?" validation object":" validation objects"),"minor");
 if(item.phase==="P82"||item.corpus==="linear-b"&&item.phase==="P77")add(box,"small","Several objects can document a single form or pair comparison.");
 const toggles=add(box,"div","");
 for(const part of ["validation","train"]){
  const n=cases.filter(x=>x.split===part).length;
  const b=button(toggles,(part==="train"?"Training":"Validation")+" · "+n,()=>{partition=part;filter="";parentKey="";draw()},partition===part);
  b.disabled=!n;
 }
 const shown=cases.filter(x=>x.split===partition);
 add(p,"div","","fork");
 const line=add(p,"div","","branches");
 for(const rel of ["supports","challenges","inconclusive"]){
  const b=button(line,rel,()=>{filter=filter===rel?"":rel;parentKey="";draw()},filter===rel);
  add(b,"b",shown.filter(x=>x.relation===rel).length);
 }
 add(p,"p","Next check · "+data.next[item.phase],"minor");
 if(parentKey){
  const links=objects.filter(x=>x.groups.includes(parentKey));
  const a=add(p,"aside","");
  add(a,"strong",parentKey+" · shared evidence");
  add(a,"p",Object.entries(data.meta[parentKey]||{}).map(([k,v])=>k+" · "+v).join(" / ")||"No additional catalogue fields","minor");
  add(a,"p","Claims using this object in the current run");
  for(const id of new Set(links.map(x=>x.claim_id))){
   const x=links.find(x=>x.claim_id===id);
   button(a,x.phase+" · "+x.subject+" · "+x.claim,()=>{
    el("phase").value="";el("search").value="";const g=parentKey;resetClaim(id);partition=x.split;parentKey=g;draw()
   },id===current);
  }
  button(a,"Show all objects",()=>{parentKey="";draw()});
 }
 const rows=shown.filter(x=>(!filter||x.relation===filter)&&(!parentKey||x.groups.includes(parentKey)));
 if(!rows.length)add(p,"p","No observations for this selection. Press the same count to clear the filter.");
 for(const x of rows){
  const card=add(p,"div","","record");
  add(card,"span",x.relation+"  ","tag "+x.relation);
  for(const g of x.groups)button(card,g,()=>{parentKey=g;draw();el('panel').scrollIntoView({block:'start'})},g===parentKey);
  add(card,"p",x.detail);
  add(card,"p","Alternative · "+x.alternative,"minor");
  add(card,"small",x.source+" · observation "+(x.index+1));
 }
}
function update(){current="";draw();el("list").scrollTop=0}
el("reset").onclick=()=>{el("search").value="";el("arm").value="full";el("phase").value="";update()};
el("arm").onchange=update;el("phase").onchange=update;el("search").oninput=update;draw();
"""


def render(plan, progress, highlights, claims, cases, net, notes):
    mode = "CPU replay" if plan["public_only"] else "GPU queue"
    page = [HEAD, f'{mode} · {progress["completed"]} of {progress["planned"]} runs verified · '
            f'{progress["graph_nodes"]:,} nodes · {progress["graph_edges"]:,} links</div></header><main>', EXPLORER]
    meta = {n["label"]:{} for n in net["nodes"] if n["type"]=="object"}
    by_id = {n["id"]:n for n in net["nodes"]}
    for edge in net["edges"]:
        target = by_id[edge["target"]]
        if target["type"] == "metadata":
            meta[by_id[edge["source"]]["label"]][target["field"]] = target["label"]
    raw = json.dumps(dict(claims=claims, cases=cases, next=FOLLOWUP, meta=meta),
                     allow_nan=False, ensure_ascii=False, separators=(",",":"))
    page.append('<script type="application/json" id="payload">'+raw.replace("<","\\u003c")+'</script><script>'+SCRIPT+'</script>')
    page.append("""<section id="scores"><div class="eyebrow">Paired development runs</div>
<h2>Selected and full training</h2>
<p>Selected averages the 17, 42 and 73 samples. Full uses all eligible training groups. Both use the same validation panel. Higher scores are better. Gains subtract each run’s control on the original scale.</p>
<aside>Each experiment has a different question. An arithmetic match or sequence ending cannot establish a translation. Reusing these objects makes the comparisons exploratory. The graph records alternative explanations and shared witnesses. Its assessment labels describe the observations and carry no calibrated probability.</aside>
<div class="scroll"><table><thead><tr><th>Study<th>Dataset<th>Score<th>N<th>Method<th>Control<th>Selected<th>Full<th>Full control<th>Full gain</tr></thead><tbody>""")
    for row in highlights:
        cells = [str(row[k]) for k in ("phase","dataset","metric","n","method","control")]
        cells.extend(format(row[k], ".4f") for k in ("selected_mean","full","full_control"))
        cells.append(format(row["full_gain"],"+.4f"))
        page.append("<tr>"+"".join("<td>"+escape(value)+"</td>" for value in cells)+"</tr>")
    page.append(f'</tbody></table></div><p>{progress["blocked_rows"]} blocked and {progress["unpaired_rows"]} unpaired metric rows. '
                'Open the audit for partial results. N counts checks, cases, objects or pairs according to the task.</p>')
    page.append("""<p class="minor">Top-1 gives first-choice credit. One minus Brier rewards well-estimated probabilities. Average precision measures ranking. Pair AUC compares like and unlike pairs, with half credit for unsupported comparisons. Several pairs can share a form.</p>
<h3>Interpretation checks</h3><p>P78 compares different transcriptions of some of the same objects. AB164 is held aside because the catalogues disagree. Linear A findspot is local to a site. The Greek material check uses a controlled vocabulary.</p>""")
    page.extend(f'<p class="minor">{escape(text)}</p>' for text in notes)
    page.append('</section><section id="audit"><h2>Scores, controls and audit</h2><p>Δ is full minus the selected mean. SD measures variation across overlapping training samples.</p>')
    return "".join(page)
