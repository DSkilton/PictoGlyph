export const centreCrop = Object.freeze({x:0,y:0,turn:0,zoom:100});

export function fitImage({width,height}) {
    return {...centreCrop, zoom:100*Math.min(width,height)/Math.max(width,height)};
}

const size = 96;
const grid = 24;

function threshold(pixels) {
    const histogram = new Uint32Array(256);
    let total = 0;
    for (const shade of pixels) {
        histogram[shade]++;
        total += shade;
    }
    let best = 0, split = 0, weight = 0, sum = 0;
    for (let i = 0; i < 255; i++) {
        weight += histogram[i];
        sum += i * histogram[i];
        const rest = pixels.length - weight;
        if (!weight || !rest) continue;
        const separation = weight * rest * (sum / weight - (total - sum) / rest) ** 2;
        if (separation > best) {
            best = separation;
            split = i;
        }
    }
    if (Math.sqrt(best) / pixels.length < 6) throw new Error('Too little contrast. Try a sharper photo in even light.');
    return split;
}

export function describeInk(pixels) {
    if (pixels.length !== size*size) throw new Error('Unexpected image dimensions.');
    const cut = threshold(pixels);
    let dark = 0;
    for (let i=0; i<size; i++) {
        for (const index of [i,pixels.length-1-i,i*size,(i+1)*size-1]) dark += pixels[index]<=cut;
    }
    const inkIsDark = dark < size*2;
    let left=size, top=size, right=0, bottom=0;
    const ink = [];
    for (let y=0; y<size; y++) {
        for (let x=0; x<size; x++) {
            if ((pixels[y*size+x]<=cut) !== inkIsDark) continue;
            ink.push([x,y]);
            left=Math.min(left,x);
            right=Math.max(right,x);
            top=Math.min(top,y);
            bottom=Math.max(bottom,y);
        }
    }
    const width = right-left+1;
    const height = bottom-top+1;
    if (ink.length<30 || width<4 || height<4 || ink.length>0.76*width*height)
        throw new Error('No distinct sign found. Keep one whole sign inside the crop with a plain border.');
    const vector = new Float32Array(grid * grid);
    const scale = (grid-3)/Math.max(width,height);
    for (const [x,y] of ink) {
        const col = (grid-1)/2+(x-(left+right)/2)*scale;
        const row = (grid-1)/2+(y-(top+bottom)/2)*scale;
        const j = Math.floor(col), i = Math.floor(row);
        for (const u of [i,i+1]) for (const v of [j,j+1]) vector[u*grid+v] += (1-Math.abs(u-row))*(1-Math.abs(v-col));
    }
    const norm = Math.hypot(...vector);
    return vector.map(x => x / norm);
}

export function rankShapes(query, references) {
    const ranked = references.map(({record,vector}) => ({
        record, score:Math.min(1,vector.reduce((sum,value,i)=>sum+value*query[i],0))
    })).sort((a,b)=>b.score-a.score);
    return ranked[0]?.score >= 0.68 ? ranked.slice(0,3) : [];
}

export function descriptor(source) {
    const canvas = document.createElement('canvas');
    canvas.width=canvas.height=size;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='white';
    ctx.fillRect(0,0,size,size);
    ctx.drawImage(source,0,0,size,size);
    const data=ctx.getImageData(0,0,size,size).data;
    const grey = new Uint8Array(size*size);
    for (let i=0;i<grey.length;i++) grey[i]=(data[4*i]*3+data[4*i+1]*6+data[4*i+2])/10;
    return describeInk(grey);
}

export async function referenceImage(src) {
    const image=new Image(384,384);
    image.src=src;
    await image.decode();
    return image;
}

export function drawCrop(canvas,image,{zoom,turn,x,y}) {
    const ctx=canvas.getContext('2d');
    const length=canvas.width;
    ctx.fillStyle='white';
    ctx.fillRect(0,0,length,length);
    const ratio=length*zoom/100/Math.min(image.width,image.height);
    const width=image.width*ratio, height=image.height*ratio;
    ctx.save();
    ctx.translate(length/2,length/2);
    ctx.rotate(turn*Math.PI/2);
    const [px,py]=[[x,y],[y,-x],[-x,-y],[-y,x]][turn];
    ctx.drawImage(image,-width/2-px*Math.max(0,width-length)/200,-height/2-py*Math.max(0,height-length)/200,width,height);
    ctx.restore();
}

export function jpegCrop(canvas) {
    return new Promise((resolve,reject) => canvas.toBlob(blob => {
        if (blob?.type==='image/jpeg' && blob.size<=220*1024) resolve(blob);
        else reject(new Error('Could not prepare this crop. Try a smaller image.'));
    },'image/jpeg',0.9));
}

export function validatePrediction(model,data) {
    if (!data || data.version!==model.version || data.model!==model.model || data.script!==model.script ||
        !Array.isArray(data.candidates) || data.candidates.length!==3 ||
        new Set(data.candidates.map(row=>row?.label)).size!==3 ||
        (model.labels && data.candidates.some(row=>!model.labels.includes(row?.label))) ||
        !data.candidates.every((row,i) => typeof row?.label==='string' && row.label.length>0 && row.label.length<=96 &&
            Number.isFinite(row.score) && row.score>=0 && row.score<=1 && (!i || row.score<=data.candidates[i-1].score)))
        throw new Error('The model response changed. Reopen Photo and check the model version.');
    return data.candidates.map(({label,score})=>({label,score}));
}
