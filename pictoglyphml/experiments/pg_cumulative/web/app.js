const info=JSON.parse($("info").textContent);
const {nodes,edges,sources}=JSON.parse($("payload").textContent);
$("payload").remove();
const facets={
    script:"Writing system",language:"Language",kind:"Record type",representation:"Representation",
    origin:"Source or study",relation:"Relationship",site:"Site or place",region:"Region",period:"Period",
    date:"Dates as recorded",material:"Material",object_type:"Object type",style:"Style",genre:"Genre",motif:"Motif",collection:"Collection",
    corpus:"Corpus",outcome:"Evidence for or against",phase:"Experiment",arm:"Training selection",
    split:"Data partition",status:"Status",language_class:"Language class",category:"Unicode category"
};
const shortlist=["Linear A","Egyptian hieroglyphs","Coptic alphabet","Maya hieroglyphs","Demotic","Greek alphabet",
    "Linear B","Cuneiform","Indus signs","Hiragana","Phoenician alphabet","Latin alphabet","Han","Arabic","Old Persian cuneiform",
    "Egyptian","Coptic","Ancient Greek","Classic Mayan","Akkadian","Mycenaean Greek","Japanese"];
const missing="Not recorded";
const all=Array.from(nodes.keys()),offset=new Uint32Array(nodes.length+1);
for(const [a,,b] of edges){offset[a+1]++;if(b!==a)offset[b+1]++;}
for(let i=1;i<offset.length;i++)offset[i]+=offset[i-1];
const index=new Uint32Array(offset[nodes.length]);
{
    const next=offset.slice();
    edges.forEach(([a,,b],i)=>{index[next[a]++]=i;if(a!==b)index[next[b]++]=i;});
}
function links(i){return index.subarray(offset[i],offset[i+1]);}
function other(i,j){return edges[j][0]===i?edges[j][2]:edges[j][0];}
function fmt(x){return typeof x==="object"?JSON.stringify(x):String(x);}
function fold(s){return String(s).toLowerCase().normalize("NFKC").replace(/mayan/g,"maya").replace(/[\s._‐‑–—→-]/g,"");}
function fields(i,key){
    const n=nodes[i],out=[];
    const add=x=>{
        if(Array.isArray(x)){x.forEach(add);return;}
        if(x==null||x===""||typeof x==="object")return;
        let label=String(x);
        if(key==="site"&&label===label.toLowerCase())label=label.replace(/(^|\s)\p{L}/gu,c=>c.toUpperCase());
        if(!out.includes(label))out.push(label);
    };
    if(key==="kind")return [n[1]];
    if(key==="relation"){
        const values=new Set();
        for(const j of links(i))values.add(edges[j][1]);
        return values.size?[...values]:[missing];
    }
    for(const [src,m] of n[3]){
        if(key==="origin")add(sources[src]);
        else if(key==="site")add(m.site??m.place);
        else if(key==="date")add(m.date??[m.date_start,m.date_end].filter(x=>x!=null).join(" to "));
        else if(key==="object_type")add(m.object_type??m.object);
        else if(key==="split")add(m.split??m.partition);
        else add(m[key]);
    }
    return out.length?out:[missing];
}
const priority = key => {const i=shortlist.indexOf(key);return key===missing?99:i<0?50:i;};
function bins(items,key){
    const book=new Map();
    for(const i of items)for(const label of fields(i,key)){
        if(!book.has(label))book.set(label,{key,label,members:[]});
        book.get(label).members.push(i);
    }
    const sorted=Array.from(book.values()).sort((a,b)=>priority(a.label)-priority(b.label)||
        b.members.length-a.members.length||a.label.localeCompare(b.label,"en",{numeric:true}));
    sorted.forEach((g,i)=>g.color=g.label===missing?"#8398ae":colors[i%colors.length]);
    return sorted;
}
let evidence=new Map();
function objectSigns(items){
    const found=new Map();
    for(const i of items){
        if(nodes[i][1]!=="object")continue;
        for(const j of links(i)){
            const [a,r,b]=edges[j];
            if(a!==i||r!=="contains_sign")continue;
            if(!found.has(b))found.set(b,new Set());
            found.get(b).add(i);
        }
    }
    return found;
}
function localLinks(id){
    if(!state.witness||!evidence.has(id)){
        if(!["subject","sign","candidate","hypothesis","pattern","word"].includes(nodes[id][1]))return links(id);
        const direct=links(id);
        if(direct.length>4000)return direct;
        const score=j=>["matches_catalogue_label","matches_unicode_identifier","sign_1","sign_2","sign_3","in_script"].includes(edges[j][1])?0:1;
        return Array.from(direct).sort((a,b)=>score(a)-score(b));
    }
    const here=evidence.get(id),first=[],rest=[];
    for(const j of links(id))(here.has(other(id,j))?first:rest).push(j);
    return first.concat(rest);
}
const searchCache=[];
function find(items,text){
    const term=fold(text);
    if(!term)return items;
    const exact=[],prefix=[],matched=[];
    for(const i of items){
        const [id,,label,records]=nodes[i];
        const name=fold(label);
        if(name===term||id.toLowerCase()===text.trim().toLowerCase())exact.push(i);
        else if(name.startsWith(term))prefix.push(i);
        else{
            if(!searchCache[i])searchCache[i]=fold(id+"|"+records.map(([,m])=>
                [m.catalogue,m.reference,m.alternate_label,m.iso_639_3,m.script,m.language,m.site,m.codepoint,m.details?.aliases].filter(Boolean).join("|")).join("|"));
            if(name.includes(term)||searchCache[i].includes(term))matched.push(i);
        }
    }
    return exact.concat(prefix,matched);
}
const initial=()=>({focus:null,witness:false,facet:"script",filters:{},mode:"space",text:"",groupText:"",page:0,depth:1});
let state=initial(),visible=[],groups=[],historyStack=[],groupCount=80,timer=null;
const display=network(p=>p.list?commit({mode:"list"}):p.key?select(p.key,p.label):focusNode(p.id));
function commit(changes,save=true){
    clearTimeout(timer);
    if(save){historyStack.push(state);if(historyStack.length>80)historyStack.shift();}
    state={...state,...changes};
    document.body.classList.remove("open");
    render();
}
function back(){
    if(historyStack.length){state=historyStack.pop();commit({},false);}
    else commit({focus:null},false);
}
function select(key,value){
    const filters={...state.filters};
    if(value==null)delete filters[key];
    else if(filters[key]===value){commit({focus:null,mode:"list",page:0});return;}
    else filters[key]=value;
    commit({filters,witness:false,facet:key,focus:null,page:0,groupText:"",mode:"space"});
}
function focusNode(id){
    if(state.focus!==id)commit({focus:id,mode:"space",depth:1});
}
function record(id){
    const [,kind,label]=nodes[id];
    return {id,label,color:tint(kind),info:kind+" · "+number(links(id).length)+" links"};
}
function sample(group,max){
    const a=group.members;
    if(a.length<=max)return a;
    const chosen=new Set(a.slice(0,4));
    for(let i=0;i<max-4;i++)chosen.add(a[Math.floor(4+i*(a.length-4)/(max-4))]);
    return [...chosen];
}
function overview(){
    let parts=groups;
    if(state.filters[state.facet]!=null){
        const one=parts.find(x=>x.label===state.filters[state.facet]);
        parts=one?[one]:[];
    }
    if(state.witness)parts=visible.length?[{key:"kind",label:"Signs",members:visible,color:colors[0],list:true}]:[];
    if(parts.length===1&&state.facet!=="kind"&&visible.length>1){
        const sub=bins(visible,"kind");
        if(sub.length>1)parts=sub;
    }
    const selection=parts.slice(0,15).map(g=>({
        key:g.key,label:g.label,color:g.color,list:g.list,info:number(g.members.length)+" records · "+facets[g.key],
        sample:sample(g,parts.length===1?230:60).map(record)
    }));
    const membership=new Uint8Array(nodes.length),selected=new Set(),bridges=[],actual=[],pairs=new Set();
    parts.slice(0,15).forEach((g,k)=>{
        for(const id of g.members)if(!membership[id])membership[id]=k+1;
        for(const item of selection[k].sample)selected.add(item.id);
    });
    for(let i=0;i<edges.length;i++){
        const [a,,b]=edges[i],x=membership[a],y=membership[b];
        if(!x||!y)continue;
        if(x!==y){
            const pair=Math.min(x,y)*16+Math.max(x,y);
            if(!pairs.has(pair)){pairs.add(pair);bridges.push([x-1,y-1]);}
        }
        if(actual.length<750&&selected.has(a)&&selected.has(b))actual.push([a,b]);
    }
    display({groups:selection,total:parts.length,links:actual,bridges});
}
function neighbourhood(id){
    const two=state.depth===2,seen=new Set([id]),items=[],lines=[];
    const limit=two?65:200;
    function visit(i,depth,max){
        for(const j of localLinks(i)){
            const to=other(i,j);
            if(!seen.has(to)&&items.length<max){
                items.push({...record(to),depth});seen.add(to);
            }
            if(seen.has(to)&&lines.length<1300)lines.push([i,to]);
            if(items.length>=max)break;
        }
    }
    visit(id,1,limit);
    if(two)for(const item of items.slice()){
        if(items.length>=220)break;
        visit(item.id,2,Math.min(220,items.length+10));
    }
    display({focus:id,groups:[],center:{...record(id),color:"#77efcd"},items,links:lines,two});
}
function groupList(){
    const container=$("groups");
    container.replaceChildren();
    const term=fold(state.groupText);
    const filtered=term?groups.filter(g=>fold(g.label).includes(term)):groups;
    for(const group of filtered.slice(0,groupCount)){
        const b=control(container,null,()=>select(state.facet,group.label),state.filters[state.facet]===group.label?"is":"");
        el("i",null,b,"dot").style.setProperty("--c",group.color);
        el("span",group.label,b);el("small",number(group.members.length),b);
    }
    if(!filtered.length)el("p","No matching groups",container,"minor");
    if(filtered.length>groupCount)control(container,"Show more groups",()=>{groupCount+=100;groupList();});
}
function filterList(){
    const chips=$("chips");chips.replaceChildren();
    for(const [key,v] of Object.entries(state.filters)){
        const b=control(chips,cap(v,28)+"  ×",()=>select(key,null));
        b.title="Remove "+facets[key]+" · "+v;
    }
    if(state.text)control(chips,"“"+cap(state.text,22)+"” ×",()=>commit({focus:null,witness:false,text:"",page:0}));
    $("facet").value=state.facet;
    $("narrow").value=state.groupText;
    $("search").value=state.text;
    let base=all;
    for(const [key,v] of Object.entries(state.filters)){
        if(key!==state.facet)base=base.filter(i=>fields(i,key).includes(v));
    }
    base=find(base,state.text);
    groups=bins(base,state.facet);
    visible=state.filters[state.facet]==null?base:groups.find(g=>g.label===state.filters[state.facet])?.members||[];
    $("all").textContent="All groups";el("small",number(base.length),$("all"));
    $("all").classList.toggle("is",state.filters[state.facet]==null);
    const witness=$("witness");
    evidence=objectSigns(visible);
    witness.hidden=!state.witness&&(!Object.keys(state.filters).length&&!state.text||!evidence.size);
    witness.textContent=state.witness?"← Matching records":"Signs on matching objects ("+number(evidence.size)+")";
    if(state.witness)visible=[...evidence.keys()].sort((a,b)=>evidence.get(b).size-evidence.get(a).size||nodes[a][2].localeCompare(nodes[b][2]));
    groupCount=80;groupList();$("groups").scrollTop=0;
}
function records(){
    const list=$("results"),pages=$("pages"),size=60,start=state.page*size;
    list.replaceChildren();pages.replaceChildren();list.scrollTop=0;
    if(!visible.length)el("p","No records match. Try clearing a filter or the search.",list);
    for(const i of visible.slice(start,start+size)){
        const b=control(list,null,()=>focusNode(i));
        el("span",nodes[i][2],b);el("small",nodes[i][1],b);
        el("small",state.witness?number(evidence.get(i).size)+" objects":number(links(i).length)+" links",b);
    }
    const turn=change=>{state={...state,page:state.page+change};records();};
    control(pages,"← Prev",()=>turn(-1)).disabled=!start;
    el("span",number(Math.min(start+1,visible.length))+"–"+number(Math.min(start+size,visible.length))+" of "+number(visible.length),pages);
    control(pages,"Next →",()=>turn(1)).disabled=start+size>=visible.length;
}
function pair(parent,k,v){
    const part=el("div",null,parent,"pair");
    el("b",k.replaceAll("_"," "),part);el("span",fmt(v),part);
}
function inspect(id){
    const panel=$("inspect"),[uid,type,label,entries]=nodes[id];
    panel.replaceChildren();$("detail").scrollTop=0;
    const row=el("div",null,panel,"detail-top");
    el("div",type,row,"eyebrow");
    control(row,"×",()=>commit({focus:null})).setAttribute("aria-label","Close record");
    el("h2",label,panel);
    const depth=el("div",null,panel,"depth");
    for(const n of [1,2])control(depth,n===1?"Direct links":"Two hops",()=>commit({depth:n},false),state.depth===n?"on":"");
    for(const key of ["script","language","site","period","representation","catalogue","codepoint","outcome","phase","arm","status"]){
        const values=fields(id,key);
        if(values[0]!==missing)pair(panel,facets[key]||key,values.join(" · "));
    }
    if(type==="score")pair(panel,"Score",entries[0][1].value??"Unavailable");
    const details=el("details",null,panel);
    el("summary","Evidence and sources ("+entries.length+")",details);pair(details,"ID",uid);
    for(const [s,m] of entries){
        el("h3",sources[s],details);
        for(const [k,v] of Object.entries(m))pair(details,k,v);
    }
    const direct=localLinks(id);
    if(state.witness&&evidence.has(id))pair(panel,"Matching objects",number(evidence.get(id).size));
    el("h3","Connections · "+number(direct.length),panel);
    const input=el("input",null,panel);
    input.type="search";input.placeholder="Filter connections";input.setAttribute("aria-label",input.placeholder);
    const box=el("div",null,panel);box.id="links";
    const footer=el("div",null,panel);
    let limit=28;
    function drawLinks(){
        box.replaceChildren();footer.replaceChildren();
        const q=fold(input.value);
        let count=0;
        for(const j of direct){
            const [a,r,,support]=edges[j],dest=other(id,j),[,kind,name]=nodes[dest];
            if(q&&!fold([r,kind,name,nodes[dest][0]].join(" ")).includes(q))continue;
            if(++count>limit)continue;
            const b=control(box,name,()=>focusNode(dest));
            if(state.witness&&evidence.get(id)?.has(dest))el("small","Matching object",b,"match");
            el("small",(a===id?"→ ":"← ")+r.replaceAll("_"," ")+" · "+kind,b);
            const source=el("details",null,box);
            el("summary",cap(sources[[support[0]].flat()[0]],36)+(support.length>1?" +"+(support.length-1):""),source);
            for(const ref of support){
                const [s,attrs]=Array.isArray(ref)?ref:[ref,{}];
                el("b",sources[s],source);
                for(const [k,v] of Object.entries(attrs))pair(source,k,v);
            }
        }
        if(!count)el("p","No matching connections.",box,"minor");
        if(count>limit)control(footer,"More links · "+number(count-limit)+" remaining",()=>{limit+=50;drawLinks();});
    }
    input.oninput=()=>{limit=28;drawLinks();};
    drawLinks();
}
function render(){
    const focus=state.focus, isList=state.mode==="list";
    $("detail").hidden=focus==null;document.body.classList.toggle("focus",focus!=null);
    $("back").disabled=!historyStack.length;
    for(const key of ["space","list"])$(key).classList.toggle("on",state.mode===key);
    for(const key of ["map","legend","tools"])$(key).hidden=isList;
    $("rows").hidden=!isList;
    if(focus==null)filterList();
    const chosen=Object.values(state.filters);
    $("sub").textContent=focus!=null?"Connections · "+nodes[focus][1]:isList?"Record directory":facets[state.facet];
    $("title").textContent=focus!=null?nodes[focus][2]:state.witness?"Signs on matching objects":state.text?"Search results":chosen.at(-1)||"All knowledge";
    $("facts").textContent=focus!=null?number(links(focus).length)+" direct links · "+number(nodes[focus][3].length)+" descriptions":
        !chosen.length&&!state.text?number(nodes.length)+" records · "+number(edges.length)+" links · "+number(sources.length)+" sources":
        number(visible.length)+" matches in "+number(nodes.length)+" records";
    if(focus!=null){inspect(focus);neighbourhood(focus);}
    else if(isList)records();
    else overview();
}
for(const [value,label] of Object.entries(facets))el("option",label,$("facet")).value=value;
$("facet").onchange=event=>{
    commit({facet:event.target.value,witness:false,focus:null,page:0,groupText:"",mode:"space"});
    if(matchMedia("(max-width:730px)").matches)document.body.classList.add("open");
};
$("witness").onclick=()=>commit({witness:!state.witness,focus:null,mode:"list",page:0});
$("reset").onclick=()=>{historyStack=[];commit(initial(),false);};
$("back").onclick=back;
$("all").onclick=()=>select(state.facet,null);
$("clear").onclick=()=>commit(initial());
$("narrow").oninput=e=>{state={...state,groupText:e.target.value};groupCount=80;groupList();$("groups").scrollTop=0;};
$("search").oninput=e=>{
    const text=e.target.value;
    clearTimeout(timer);
    timer=setTimeout(()=>commit({text,page:0,witness:false,focus:null,groupText:"",mode:text?"list":"space"},!state.text),175);
};
$("space").onclick=()=>commit({mode:"space",focus:null});
$("list").onclick=()=>commit({mode:"list",focus:null});
$("menu").onclick=()=>document.body.classList.add("open");
$("veil").onclick=$("hideMenu").onclick=()=>document.body.classList.remove("open");
$("about").onclick=()=>{
    $("coverage").textContent=number(info.run)+" verified studies · "+number(info.artifact)+" file checksums · "+number(info.skipped.length)+" skipped inputs";
    $("manifest").textContent=JSON.stringify(info,null,2);$("guide").showModal();
};
$("closeInfo").onclick=()=>$("guide").close();
document.addEventListener("keydown",e=>{
    if($("guide").open)return;
    if(e.key==="Escape"){
        if(document.body.classList.contains("open"))$("hideMenu").click();
        else if(e.target.tagName!=="INPUT")back();
    }
    if(e.key==="/"&&e.target.tagName!=="INPUT"){e.preventDefault();$("search").focus();}
});
render();
