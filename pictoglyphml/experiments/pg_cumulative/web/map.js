"use strict";
const $ = id => document.getElementById(id);
const number = value => value.toLocaleString("en-GB");
const colors = ["#63e7c6","#f4b96d","#85adff","#fa8ea6","#ba9cff","#79dbfe","#d1de77","#ff9d74","#98e599","#76a2dc","#cf9cdf","#d2c2a6","#ed7697","#73ccc2","#878fff","#65bdf0"];
const tint = key => colors[Array.from(key).reduce((n,c)=>(n*31+c.codePointAt(0))>>>0,0)%colors.length];
const el = (tag, text, parent, name="") => {
    const part=document.createElement(tag);
    if(name) part.className=name;
    if(text!=null) part.textContent=text;
    if(parent) parent.append(part);
    return part;
};
const control = (parent, text, action, name) => {
    const button=el("button",text,parent,name);
    button.onclick=action;
    return button;
};
const cap = (s,n) => s.length<=n ? s : s.slice(0,n-1)+"…";
const clamp = (n,a,b) => Math.min(b,Math.max(a,n));

function network(pick) {
    const canvas=$("map"), ctx=canvas.getContext("2d"), tip=$("tip"), pointers=new Map();
    let points=[], lines=[], targets=[], yaw=0, pitch=0, zoom=1, hovered=null, spinning=false;
    let w=0,h=0,top=0,bottom=0,frame=0,drag=0,started=0,model=null;
    function screen(){
        const pixel=Math.min(window.devicePixelRatio||1,2);
        w=canvas.clientWidth;
        h=canvas.clientHeight;
        top=$("heading").offsetHeight-5;
        bottom=w<560?64:77;
        canvas.width=Math.round(w*pixel);
        canvas.height=Math.round(h*pixel);
        ctx.setTransform(pixel,0,0,pixel,0,0);
        arrange();
    }
    function stopHover(){
        hovered=null;
        tip.hidden=true;
        canvas.style.cursor=pointers.size?"grabbing":"grab";
    }
    function arrange(){
        if(!model||!w||!h)return;
        const height=Math.max(110,h-top-bottom);
        const limit=w<490?6:w<780?9:height<410?10:15;
        const groups=model.groups.slice(0,limit), many=groups.length>1;
        const cols=Math.min(groups.length,w<490?2:w<780?3:groups.length>12?5:4);
        const rows=Math.ceil(groups.length/cols);
        const seen=new Map(), hubs=[];
        points=[]; lines=[];
        stopHover();
        const add=p=>{points.push(p);return p;};
        if(model.focus!=null){
            const center=add({...model.center,x:0,y:0,z:0,r:9,hub:true,priority:3});
            seen.set(center.id,center);
            const R=Math.min(w*.4,height*.39);
            for(const depth of [1,2]){
                const items=model.items.filter(p=>p.depth===depth);
                const radius=R*(depth===1&&model.two?.57:1);
                items.forEach((p,i)=>{
                    const angle=i*2.39996+.8, z=1-2*(i+.5)/items.length;
                    const radial=Math.sqrt(1-z*z)*.62+.38;
                    const x=radius*radial*Math.cos(angle)*clamp(w/height,.95,1.65);
                    const y=radius*radial*Math.sin(angle);
                    const p2=add({...p,x,y,z:z*radius*.75,r:depth===1?4:2.9,priority:depth===1?2:1});
                    seen.set(p.id,p2);
                });
            }
            for(const [a,b] of model.links)lines.push([seen.get(a),seen.get(b),false]);
        }else{
            groups.forEach((g,i)=>{
                const row=Math.floor(i/cols), col=i%cols, inRow=Math.min(cols,groups.length-row*cols);
                const sx=w/cols, sy=height/rows;
                const x=(col-(inRow-1)/2)*sx+(many?Math.sin(i*5)*sx*.088:0);
                const y=(row-(rows-1)/2)*sy+(many?Math.sin(i*2.14+.3)*sy*.105:0);
                const z=many?Math.cos(i*5.23)*Math.min(w,height)*.147:0;
                const r=many?Math.min(sx*.46,sy*.47):Math.min(w*.38,height*.456);
                const hub=add({...g,x,y,z,hub:true,r:6,priority:3});
                hubs.push(hub);
                const items=g.sample.slice(0,many?(w<490?24:60):230);
                items.forEach((p,j)=>{
                    const angle=j*2.39996+Math.sin(i), dz=1-2*(j+.5)/items.length;
                    const radius=r*Math.sqrt(1-dz*dz)*(.58+.53*(.5+.5*Math.sin(2.3*j+4*i)));
                    const px=x+radius*Math.cos(angle)*(many?1.07:clamp(w/height,.92,1.68));
                    const py=y+radius*Math.sin(angle);
                    const dot=add({...p,x:px,y:py,z:z+dz*r*.87,color:many?g.color:p.color,r:many?1.65+1.1*(j%6===0):3.6,priority:many?0:1});
                    seen.set(p.id,dot);
                    lines.push([hub,dot,true]);
                });
            });
            for(const [a,b] of model.links)if(seen.has(a)&&seen.has(b))lines.push([seen.get(a),seen.get(b),false]);
            for(const [a,b] of model.bridges)if(hubs[a]&&hubs[b])lines.push([hubs[a],hubs[b],false]);
        }
        const caption=$("legend");
        caption.replaceChildren();
        if(model.focus!=null){
            el("strong",number(seen.size-1)+" neighbours shown · solid lines are recorded links",caption);
            el("span","Browse all direct links in the details panel",caption);
        }else if(groups.length){
            el("strong",number(groups.length)+" of "+number(model.total)+" groups · "+number(seen.size)+" records shown",caption);
            el("span","Drag to rotate · select a group or dot · Records lists all matches",caption);
        }else el("strong","Try clearing a filter or search term.",caption);
        request();
    }
    function request(){if(!frame)frame=requestAnimationFrame(draw);}
    function draw(t){
        frame=0;
        if(!w||!h||canvas.hidden)return;
        if(spinning&&!hovered&&!pointers.size)yaw+=.0024;
        ctx.clearRect(0,0,w,h);
        const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
        for(const p of points){
            const z=p.z*cy-p.x*sy;
            p.Z=p.y*sp+z*cp;
            p.s=zoom*1.65*w/(1.65*w-p.Z);
            p.X=w/2+(p.x*cy+p.z*sy)*p.s;
            p.Y=(top+h-bottom)/2+(p.y*cp-z*sp)*p.s;
            p.R=clamp(p.r*p.s,1,15);
        }
        const sorted=points.slice().sort((a,b)=>a.Z-b.Z);
        ctx.save();
        ctx.beginPath();ctx.rect(0,top-10,w,h-top-bottom+23);ctx.clip();
        for(const p of points)if(p.hub){
            const r=Math.min(w*.19,140)*Math.min(p.s,2);
            const glow=ctx.createRadialGradient(p.X,p.Y,0,p.X,p.Y,r);
            glow.addColorStop(0,p.color+"25");glow.addColorStop(1,p.color+"00");
            ctx.fillStyle=glow;ctx.fillRect(p.X-r,p.Y-r,2*r,2*r);
        }
        for(const dotted of [true,false]){
            ctx.setLineDash(dotted?[1.5,3]:[]);
            for(const [a,b,style] of lines){
                if(style!==dotted||!a||!b)continue;
                const active=hovered&&(a===hovered||b===hovered);
                ctx.globalAlpha=active?.88:dotted?.29:a.hub&&b.hub?.28:.38;
                ctx.lineWidth=active?1.7:dotted?.85:1;
                ctx.strokeStyle=a.hub?b.color:a.color;
                ctx.beginPath();ctx.moveTo(a.X,a.Y);ctx.lineTo(b.X,b.Y);ctx.stroke();
            }
        }
        targets=[];
        for(const p of sorted){
            ctx.globalAlpha=hovered===p?1:clamp(.88+p.Z/w,.42,1);
            ctx.fillStyle=p.color;
            ctx.beginPath();ctx.arc(p.X,p.Y,p.R+(p===hovered?2:0),0,Math.PI*2);ctx.fill();
            if(p===hovered||p.hub){
                ctx.globalAlpha=.8;ctx.strokeStyle=p.color;
                ctx.beginPath();ctx.arc(p.X,p.Y,p.R+4,0,Math.PI*2);ctx.stroke();
            }
            targets.push({p,x:p.X,y:p.Y,r:Math.max(p.R+3,6)});
        }
        ctx.globalAlpha=1;
        const boxes=[];
        let labelled=0;
        for(const p of points.slice().sort((a,b)=>b.priority-a.priority)){
            if(!p.priority||(!p.hub&&labelled>Math.min(w/28,25)))continue;
            ctx.font=(p.hub?"600 ":"500 ")+(w<530?11:p.hub?13:12)+"px system-ui";
            const label=cap(p.label,p.hub?(w<490?18:27):17), width=ctx.measureText(label).width+16;
            const x=p.X-width/2,y=p.Y+(p.hub?12:7),bh=p.hub?25:21;
            if(x<2||x+width>w-2||y+bh>h-bottom+13||y<top-8) continue;
            if(boxes.some(b=>x+width>b[0]-4&&x<b[1]+4&&y+bh>b[2]-4&&y<b[3]+4))continue;
            boxes.push([x,x+width,y,y+bh]);labelled++;
            ctx.beginPath();ctx.roundRect(x,y,width,bh,7);
            ctx.fillStyle=p===hovered?"#254565":"#0c1729ee";ctx.fill();
            if(p.hub){ctx.strokeStyle=p.color+"88";ctx.lineWidth=1;ctx.stroke();}
            ctx.fillStyle=p.hub?p.color:"#d0dfec";ctx.textBaseline="middle";ctx.fillText(label,x+8,y+bh/2);
            targets.push({p,x,y,width,bh});
        }
        ctx.restore();
        if(spinning)request();
    }
    function hit(x,y){
        if(y<top-10||y>h-bottom+13)return null;
        for(let i=targets.length-1;i>=0;i--){
            const b=targets[i];
            if(b.width?x>=b.x&&y>=b.y&&x<=b.x+b.width&&y<=b.y+b.bh:Math.hypot(x-b.x,y-b.y)<=b.r)return b.p;
        }
        return null;
    }
    function zoomBy(f){zoom=clamp(zoom*f,.38,5);stopHover();request();}
    function distance(){const [a,b]=[...pointers.values()];return Math.hypot(a.x-b.x,a.y-b.y);}
    canvas.onpointerdown=e=>{
        if(e.button!==0)return;
        canvas.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
        drag=pointers.size>1?50:0;started=performance.now();stopHover();
    };
    canvas.onpointermove=e=>{
        const last=pointers.get(e.pointerId);
        if(last){
            const old=pointers.size===2?distance():0;
            const dx=e.clientX-last.x,dy=e.clientY-last.y;
            drag+=Math.hypot(dx,dy);
            pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
            if(old>0)zoomBy(distance()/old);
            else{yaw+=dx*.007;pitch-=dy*.007;request();}
            return;
        }
        const {offsetX:x,offsetY:y}=e;
        const p=hit(x,y);
        if(p!==hovered){
            hovered=p;
            if(p){
                tip.textContent=p.label;el("small",p.info,tip);tip.hidden=false;
                canvas.style.cursor="pointer";
            }else stopHover();
            request();
        }
        if(p){tip.style.left=clamp(x+13,2,w-tip.offsetWidth-4)+"px";tip.style.top=clamp(y+15,2,h-tip.offsetHeight-5)+"px";}
    };
    canvas.onpointerleave=()=>{stopHover();request();};
    canvas.onpointercancel=e=>{pointers.delete(e.pointerId);stopHover();};
    canvas.onpointerup=e=>{
        if(!pointers.delete(e.pointerId))return;
        const p=hit(e.offsetX,e.offsetY);
        stopHover();request();
        if(drag<7&&p&&!pointers.size&&performance.now()-started<1500)pick(p);
    };
    canvas.onwheel=e=>{e.preventDefault();zoomBy(Math.exp(-e.deltaY*.001));};
    function spin(value){spinning=value;$("play").classList.toggle("on",value);$("play").textContent=value?"Ⅱ":"▷";request();}
    function fit(){yaw=pitch=0;zoom=1;spin(false);stopHover();request();}
    $("fit").onclick=fit;$("plus").onclick=()=>zoomBy(1.22);$("minus").onclick=()=>zoomBy(1/1.22);
    $("play").onclick=()=>spin(!spinning);
    new ResizeObserver(screen).observe(canvas);
    return data=>{model=data;fit();screen();};
}
