"""Local Bokeh viewer: exact viewport density, bounded points, metadata drill-down and sampled 3D."""
from __future__ import annotations
import argparse, json, sqlite3
from pathlib import Path
from contextlib import closing
import numpy as np


COLOUR_FIELDS = {'collection':'Collection / partition','label':'Sign label / source hint','script':'Script','style':'Writing style','material':'Material','region':'Region','chronology':'Chronology','institution':'Institution'}
UNKNOWN = '(unknown)'


def field_value(record, field):
    if field in ('collection','label'): return str(record.get(field) or UNKNOWN)
    meta=record.get('metadata') or {}
    sources=[meta,meta.get('source_row_metadata') or {},meta.get('context') or {}]
    aliases={'style':('style','script_style','writing_style'),'chronology':('chronology','period','date_range'),'institution':('institution','recording_institution','source_institution'),'region':('region','geographical_region'),'material':('material',),'script':('script',)}
    for source in sources:
        if not isinstance(source,dict):continue
        for key in aliases.get(field,(field,)):
            value=source.get(key)
            if isinstance(value,(str,int,float)) and str(value).strip():return str(value)
    return UNKNOWN


def palette_for(names, counts, maximum=24):
    from bokeh.palettes import Category20, Dark2
    order=sorted(range(len(names)),key=lambda i:(-int(counts[i]),names[i])); known=[i for i in order if names[i]!=UNKNOWN][:maximum]
    palette=Category20[20]+Dark2[8][:4]; colors={names[i]:palette[j] for j,i in enumerate(known)}
    colors[UNKNOWN]='#7d8790';return colors


class Geometry:
    def __init__(self, root, method):
        self.root=Path(root);self.method=method;self.summary=json.loads((self.root/'summary.json').read_text())
        if self.summary['status']!='GEOMETRY_COMPLETE' or method not in self.summary: raise ValueError('No completed coordinates for method')
        self.xy=np.load(self.root/f'{method}.npy',mmap_mode='r');self.ids=np.load(self.root/'tsne_indices.npy') if method=='tsne' else np.arange(len(self.xy))
        with closing(sqlite3.connect(self.root/'points.sqlite3')) as db:
            n=db.execute('SELECT COUNT(*) FROM points').fetchone()[0];cols={};labs={};cc=np.empty(n,np.int32);lc=np.empty(n,np.int32)
            for i,c,l in db.execute('SELECT i,collection,label FROM points ORDER BY i'):
                cc[i]=cols.setdefault(c,len(cols));lc[i]=labs.setdefault(l,len(labs))
        self.collections=list(cols);self.labels=list(labs);self.col_codes=cc[self.ids];self.lab_codes=lc[self.ids]
        self.bounds=self.extent(self.xy);self._field_cache={};self.prototypes=None
        if method=='pca' and (self.root/'pca_prototypes.npz').is_file():
            with np.load(self.root/'pca_prototypes.npz',allow_pickle=False) as z:self.prototypes={k:z[k] for k in z.files}
            self.bounds=self.extent(np.vstack((np.asarray(self.xy[:,:2]),self.prototypes['coordinates'][:,:2])))

    def field(self, field):
        if field not in COLOUR_FIELDS:raise ValueError('Unknown colour field')
        if field=='collection':return self.collections,self.col_codes
        if field=='label':return self.labels,self.lab_codes
        if field in self._field_cache:return self._field_cache[field]
        names={}
        with closing(sqlite3.connect(self.root/'points.sqlite3')) as db:
            n=db.execute('SELECT COUNT(*) FROM points').fetchone()[0];codes=np.empty(n,np.int32)
            for i,raw in db.execute('SELECT i,metadata FROM points ORDER BY i'):
                value=field_value({'metadata':json.loads(raw)},field);codes[i]=names.setdefault(value,len(names))
        result=(list(names),codes[self.ids]);self._field_cache.clear();self._field_cache[field]=result;return result

    @staticmethod
    def extent(x):
        result=[]
        for axis in (0,1):
            lo=float(x[:,axis].min());hi=float(x[:,axis].max());pad=max((hi-lo)*.03,1e-6);result.extend((lo-pad,hi+pad))
        return result

    def view(self,bounds,collection='',label='',bins=400,limit=1500,field=None,category=''):
        x0,x1,y0,y1=map(float,bounds)
        if not np.isfinite(bounds).all() or x0>=x1 or y0>=y1 or not 1<=bins<=1000 or not 1<=limit<=5000: raise ValueError('Invalid viewport')
        x,y=self.xy[:,0],self.xy[:,1]; mask=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)
        if collection: mask &= self.col_codes==list(self.collections).index(collection)
        if label: mask &= self.lab_codes==list(self.labels).index(label)
        if field and category:
            names,codes=self.field(field);mask &= codes==names.index(category)
        positions=np.flatnonzero(mask); counts=np.histogram2d(y[positions],x[positions],bins=bins,range=[[y0,y1],[x0,x1]])[0]
        sample=positions if len(positions)<=limit else np.random.default_rng(2026).choice(positions,limit,replace=False)
        return counts,len(positions),sample

    def details(self, positions):
        ids=[int(self.ids[i]) for i in positions]; result={}
        with closing(sqlite3.connect(self.root/'points.sqlite3')) as db:
            for start in range(0,len(ids),500):
                batch=ids[start:start+500];sql='SELECT i,id,collection,label,metadata FROM points WHERE i IN ('+','.join('?' for _ in batch)+')'
                for i,identifier,collection,label,metadata in db.execute(sql,batch): result[i]={'id':identifier,'collection':collection,'label':label,'metadata':json.loads(metadata)}
        return [result[i] for i in ids]


def preview(g, record):
    """Decode a small verified thumbnail only for the selected original image; never extract files."""
    import base64,hashlib,io,zipfile
    from PIL import Image
    meta=record['metadata'];protocol=g.summary['input'].get('queue_protocol',{});root=protocol.get('root')
    if not root or not meta.get('path'):return None
    root=Path(root).resolve();path=(root/meta['path']).resolve()
    if not path.is_relative_to(root):raise ValueError('Source path outside dataset root')
    cap=32*1024**2
    if meta.get('kind')=='zip':
        with zipfile.ZipFile(path) as z:
            member=z.getinfo(meta['archive_member_or_row'])
            if member.file_size>cap:raise ValueError('Selected image exceeds preview limit')
            data=z.read(member)
    elif meta.get('kind')=='image':
        if path.stat().st_size>cap:raise ValueError('Selected image exceeds preview limit')
        data=path.read_bytes()
    else:return None
    if hashlib.sha256(data).hexdigest()!=record['id']:raise ValueError('Source bytes no longer match SHA-256')
    with Image.open(io.BytesIO(data)) as image:
        image.thumbnail((360,360));out=io.BytesIO();image.convert('RGB').save(out,format='PNG');return base64.b64encode(out.getvalue()).decode('ascii')


def document(doc,geometry):
    from bokeh.layouts import column,row
    from bokeh.models import ColumnDataSource, Div, Select, Button, LinearColorMapper, HoverTool, Range1d
    from bokeh.plotting import figure
    from bokeh.palettes import Greys256
    from html import escape
    g=geometry; x0,x1,y0,y1=g.bounds
    status=Div(styles={'font-size':'15px'});details=Div(text='Select a point to see source evidence.',width=1000,styles={'font-size':'14px'});legend=Div(width=1050,styles={'font-size':'14px','line-height':'1.8'})
    collection=Select(title='Collection / partition',value='',options=[('','All')]+[(str(v),str(v)) for v in g.collections],width=240)
    label=Select(title='Sign label / source hint',value='',options=[('','All')]+[(str(v),str(v)) for v in g.labels],width=240)
    colour=Select(title='Colour by',value='label',options=list(COLOUR_FIELDS.items()),width=210)
    category=Select(title='Selected category',value='',options=[('','All')],width=240);reset=Button(label='Reset view',width=100)
    source=ColumnDataSource(dict(x=[],y=[],pos=[],identifier=[],label=[],collection=[],colour=[],value=[]));density=ColumnDataSource(dict(image=[],x=[],y=[],dw=[],dh=[]));mapper=LinearColorMapper(palette=Greys256,low=0,high=1)
    title='Original visual embeddings' if g.summary['input']['source_type']=='exploratory_queue' else 'Learned development embeddings'
    p=figure(title=f'{g.method.upper()} — {title}',width=1100,height=690,x_range=Range1d(x0,x1),y_range=Range1d(y0,y1),tools='pan,wheel_zoom,box_zoom,reset,tap',active_scroll='wheel_zoom',x_axis_label='Component 1',y_axis_label='Component 2')
    p.title.text_font_size='20px';p.axis.axis_label_text_font_size='16px';p.axis.major_label_text_font_size='13px';p.image(image='image',x='x',y='y',dw='dw',dh='dh',source=density,color_mapper=mapper,global_alpha=.45)
    points=p.scatter('x','y',source=source,size=8,alpha=.82,color='colour',line_color=None);p.add_tools(HoverTool(renderers=[points],tooltips=[('ID','@identifier'),('Collection','@collection'),('Label','@label'),('Colour value','@value')]));pending=[None]
    if g.prototypes is not None:
        z=g.prototypes; ps=ColumnDataSource(dict(x=z['coordinates'][:,0],y=z['coordinates'][:,1],label=z['labels'],support=z['support']));pr=p.scatter('x','y',source=ps,marker='diamond',size=13,color='#e89c24',line_color='#252525',legend_label='Reference prototype (PCA)');p.legend.label_text_font_size='14px';p.add_tools(HoverTool(renderers=[pr],tooltips=[('Prototype','@label'),('Reference groups','@support')]))
    def refresh():
        pending[0]=None; bounds=(p.x_range.start,p.x_range.end,p.y_range.start,p.y_range.end)
        try:counts,n,sample=g.view(bounds,collection.value,label.value,field=colour.value,category=category.value)
        except ValueError as exc:status.text=escape(str(exc));return
        image=np.log1p(counts);mapper.high=max(1,float(image.max()));a,b,c,d=bounds;density.data=dict(image=[image],x=[a],y=[c],dw=[b-a],dh=[d-c]);rows=g.details(sample);names,codes=g.field(colour.value);colours=palette_for(names,np.bincount(codes,minlength=len(names)));values=[names[i] for i in codes[sample]]
        # Give a selected rare category its own colour instead of grouping it as other.
        if category.value and category.value!=UNKNOWN:colours[category.value]='#0072b2'
        source.selected.indices=[];source.data=dict(x=g.xy[sample,0],y=g.xy[sample,1],pos=sample.tolist(),identifier=[r['id'] for r in rows],collection=[r['collection'] for r in rows],label=[r['label'] for r in rows],colour=[colours.get(v,'#b7a0a0') for v in values],value=values)
        seen=set(values);pairs=[(v,c) for v,c in colours.items() if v in seen]
        if seen-set(colours):pairs.append(('Other categories (use category filter)','#b7a0a0'))
        legend.text='<b>'+escape(COLOUR_FIELDS[colour.value])+'</b> &nbsp; '+ ' &nbsp; '.join(f'<span style="color:{c};font-size:18px">●</span> {escape(v)}' for v,c in pairs)
        status.text=f'<b>{n:,}</b> exact points in viewport / {len(g.xy):,} projected; {len(sample):,} selectable coloured points. Grey density represents all filtered points; colours represent the selectable sample, not every pixel.'
    def schedule(attr,old,new):
        if pending[0] is not None:doc.remove_timeout_callback(pending[0])
        pending[0]=doc.add_timeout_callback(refresh,180)
    def change_colour(attr,old,new):
        names,_=g.field(colour.value);category.value='';category.options=[('','All')]+[(v,v) for v in sorted(names)];schedule(attr,old,new)
    def selected(attr,old,new):
        if new:
            r=g.details([source.data['pos'][new[0]]])[0];thumbnail=''
            try:
                image=preview(g,r)
                if image:thumbnail='<img alt="Verified source image" src="data:image/png;base64,'+image+'">'
            except Exception as exc:thumbnail='<p>Preview unavailable: '+escape(str(exc))+'</p>'
            details.text=thumbnail+'<pre style="white-space:pre-wrap">'+escape(json.dumps(r,indent=2,ensure_ascii=False))+'</pre>'
    for ran in (p.x_range,p.y_range):
        for attr in ('start','end'):ran.on_change(attr,schedule)
    collection.on_change('value',schedule);label.on_change('value',schedule);category.on_change('value',schedule);colour.on_change('value',change_colour);source.selected.on_change('indices',selected)
    def reset_view():p.x_range.start,p.x_range.end,p.y_range.start,p.y_range.end=g.bounds
    reset.on_click(reset_view);doc.title='PictoGlyph geometry';names,_=g.field(colour.value);category.options=[('','All')]+[(v,v) for v in sorted(names)];doc.add_root(column(Div(text='<h2>PictoGlyph — large-scale embedding explorer</h2>'),row(colour,category,collection,label,reset),status,p,legend,details));refresh()


def export_3d(g,path,limit=50000,color='label'):
    if g.xy.shape[1]<3: raise ValueError('This method only has 2D coordinates')
    import plotly.graph_objects as go
    if not 1<=limit<=100000:raise ValueError('3D sample limit must be 1–100000')
    if color not in COLOUR_FIELDS:raise ValueError('Unknown colour field')
    sample=np.sort(np.random.default_rng(2026).choice(len(g.xy),min(limit,len(g.xy)),replace=False));rows=g.details(sample);x=g.xy[sample];buttons=[];styles={}
    for field,caption in COLOUR_FIELDS.items():
        values=[field_value(r,field) for r in rows];names,codes=np.unique(values,return_inverse=True);palette=palette_for(names.tolist(),np.bincount(codes));ordered=list(palette)+['Other categories'];mapped={v:i for i,v in enumerate(ordered)};colors=[palette.get(v,'#b7a0a0') for v in ordered];n=len(colors);scale=[]
        for i,c in enumerate(colors):scale.extend([[i/n,c],[(i+1)/n,c]])
        marker={'size':3,'opacity':.8,'color':[mapped.get(v,n-1) for v in values],'cmin':-.5,'cmax':n-.5,'colorscale':scale,'showscale':True,'colorbar':{'title':{'text':caption,'font':{'size':16}},'tickvals':list(range(n)),'ticktext':ordered,'tickfont':{'size':13}}};styles[field]=(marker,values);buttons.append(dict(label=caption,method='restyle',args=[{'marker':[marker],'text':[values]}]))
    marker,values=styles[color];custom=[[r['id'],r['label'],r['collection']] for r in rows];fig=go.Figure(go.Scatter3d(x=x[:,0],y=x[:,1],z=x[:,2],mode='markers',marker=marker,text=values,customdata=custom,hovertemplate='ID: %{customdata[0]}<br>Label: %{customdata[1]}<br>Collection: %{customdata[2]}<br>Colour: %{text}<extra></extra>'))
    if g.prototypes is not None:
        z=g.prototypes;pts=z['coordinates'];fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],text=z['labels'],customdata=z['support'],mode='markers',name='Reference prototypes',marker={'symbol':'diamond','size':7,'color':'#e89c24','line':{'color':'#252525','width':1}},hovertemplate='Prototype: %{text}<br>Reference groups: %{customdata}<extra></extra>'))
        for button in buttons:button['args'].append([0])
    axis={'title':{'font':{'size':16}},'tickfont':{'size':13}}
    fig.update_layout(title={'text':f'{g.method.upper()} — {len(sample):,} of {len(g.xy):,} points (sample)','font':{'size':24}},font={'size':14},scene={'xaxis':{**axis,'title':{'text':'Component 1','font':{'size':16}}},'yaxis':{**axis,'title':{'text':'Component 2','font':{'size':16}}},'zaxis':{**axis,'title':{'text':'Component 3','font':{'size':16}}}},updatemenus=[{'buttons':buttons,'active':list(COLOUR_FIELDS).index(color),'x':0,'y':1.10,'font':{'size':14}}],margin={'t':110,'r':40,'l':20,'b':20},height=800);fig.write_html(path,include_plotlyjs=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--method',choices=['pca','umap','tsne'],default='pca');p.add_argument('--port',type=int,default=5006);p.add_argument('--html3d',type=Path);p.add_argument('--limit3d',type=int,default=50000);p.add_argument('--color',choices=list(COLOUR_FIELDS),default='label');a=p.parse_args();g=Geometry(a.source,a.method)
    if a.html3d:export_3d(g,a.html3d,a.limit3d,a.color);return
    from bokeh.server.server import Server
    server=Server({'/':lambda doc:document(doc,g)},address='127.0.0.1',port=a.port,allow_websocket_origin=[f'localhost:{a.port}',f'127.0.0.1:{a.port}']);server.start();print(f'Open http://localhost:{a.port}',flush=True);server.io_loop.start()
if __name__=='__main__':main()
