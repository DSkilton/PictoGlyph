"""Inspect downloaded source schemas without running scripts or extracting archives."""
import argparse
import csv
import json
import os
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from pictoglyphml.experiments.inventory_common import new_output, finish, write_csv, digest, stamp
from pictoglyphml.experiments.visualisation_charts import FigureCollection

MAX_SAMPLE=1024*1024


def structure(value, depth=0):
    """Describe a small sample of field names and types without copying data values."""
    if depth>=4:
        return type(value).__name__
    if isinstance(value,dict):
        return {'type':'object','field_count':len(value),'fields':{str(k):structure(v,depth+1) for k,v in list(value.items())[:60]}}
    if isinstance(value,list):
        return {'type':'array','length':len(value),'first':structure(value[0],depth+1) if value else None}
    return type(value).__name__


def describe(path):
    """Inspect one metadata file or archive using bounded, non-executing readers."""
    name=path.name.lower()
    if name.endswith(('.zip','.tar','.tar.gz','.tgz','.tar.bz2','.tar.xz')):
        kinds=Counter(); examples=[]; count=0; uncompressed=0; truncated=False
        if name.endswith('.zip'):
            with zipfile.ZipFile(path) as archive:
                for m in archive.infolist():
                    if count>=100000: truncated=True; break
                    count+=1; uncompressed+=m.file_size; kinds[Path(m.filename).suffix.lower() or '(none)']+=1
                    if len(examples)<60 or (len(examples)<120 and m.filename.lower().endswith(('.json','.jsonld','.csv','.xml','.txt'))): examples.append(m.filename)
        else:
            with tarfile.open(path,'r|*') as archive:
                for m in archive:
                    if count>=100000 or uncompressed + m.size > 2*1024**3: truncated=True; break
                    count+=1; uncompressed+=m.size; kinds[Path(m.name).suffix.lower() or '(none)']+=1
                    if len(examples)<60 or (len(examples)<120 and m.name.lower().endswith(('.json','.jsonld','.csv','.xml','.txt'))): examples.append(m.name)
        return {'type':'archive_listing','members_seen':count,'listed_uncompressed_bytes':uncompressed,'extensions':dict(kinds),'examples':examples,'truncated':truncated,'extracted':False}
    with path.open('rb') as stream:
        raw=stream.read(MAX_SAMPLE+1)
    sample=raw[:MAX_SAMPLE].decode('utf-8',errors='replace'); truncated=len(raw)>MAX_SAMPLE
    if name.endswith('.jsonl'):
        lines=sample.splitlines(); lines=lines[:-1] if truncated else lines
        records=[json.loads(x) for x in lines[:3] if x.strip()]
        return {'type':'jsonl','sample_rows':[structure(x) for x in records]}
    if name.endswith(('.json','.jsonld')):
        if truncated:
            return {'type':'json','sample_truncated':True,'candidate_keys':list(dict.fromkeys(re.findall(r'"([^"\\]{1,100})"\s*:',sample)))[:80]}
        return structure(json.loads(sample))
    if name.endswith(('.csv','.tsv')):
        row=next(csv.reader(sample.splitlines(),delimiter='\t' if name.endswith('.tsv') else ','),[])
        return {'type':'tabular','header':row[:100]}
    if name.endswith('.js'):
        return {'type':'javascript_data_not_executed','declarations':list(dict.fromkeys(re.findall(r'\b(?:var|let|const)\s+([A-Za-z_$][\w$]*)\s*=',sample)))[:100],'candidate_object_keys':list(dict.fromkeys(re.findall(r'"([^"\\]{1,80})"\s*:',sample)))[:80],'sample_truncated':truncated}
    if name.endswith('.html'):
        from html.parser import HTMLParser
        class Tags(HTMLParser):
            """Count HTML elements without loading external resources."""
            def __init__(self): super().__init__(); self.tags=Counter(); self.classes=Counter()
            def handle_starttag(self,tag,attrs):
                self.tags[tag]+=1
                for token in (dict(attrs).get('class') or '').split(): self.classes[token]+=1
        parser=Tags();parser.feed(sample)
        return {'type':'html','tags':dict(parser.tags.most_common(40)),'classes':dict(parser.classes.most_common(60)),'sample_truncated':truncated}
    return {'type':'not_parsed'}


def analyse(source,output,max_files=50000,max_metadata=100):
    """Create a structural audit of one source, with no data writes or external downloads."""
    source=Path(source).resolve(strict=True)
    if max_files<1 or max_metadata<1: raise ValueError('Positive scan limits required')
    entries=[]; descriptions=[]; counts=Counter(); errors=[]; truncated=False
    if source.is_file():
        files=iter([source]); root=source.parent
    else:
        root=source
        def walk():
            for base,dirs,names in os.walk(root,followlinks=False):
                dirs[:]=sorted(d for d in dirs if d not in {'.git','.cache'} and not (Path(base)/d).is_symlink())
                for n in sorted(names):
                    p=Path(base)/n
                    if not p.is_symlink() and p.is_file(): yield p
        files=walk()
    for p in files:
        if len(entries)>=max_files: truncated=True; break
        before=stamp(p); rel=p.relative_to(root).as_posix(); ext=p.suffix.lower() or '(none)'; counts[ext]+=1
        entries.append((rel,before['size'],ext))
        eligible=p.name.lower().endswith(('.json','.jsonl','.jsonld','.csv','.tsv','.js','.html','.zip','.tar','.tar.gz','.tgz','.tar.bz2','.tar.xz'))
        if eligible and len(descriptions)<max_metadata:
            try:
                info=describe(p)
                if stamp(p)!=before: raise ValueError('File changed during inspection')
                descriptions.append({'path':rel,'bytes':before['size'],'schema':info})
            except (OSError,ValueError,zipfile.BadZipFile,tarfile.TarError) as exc:
                errors.append((rel,str(exc)));descriptions.append({'path':rel,'error':str(exc)})
    output=new_output(output,source)
    write_csv(output/'files.csv',['path','bytes','extension'],entries)
    write_csv(output/'issues.csv',['path','detail'],errors)
    (output/'schemas.json').write_text(json.dumps(descriptions,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    figures=FigureCollection(output);top=counts.most_common(20)
    figures.bars('file_types','Source file types (bounded inspection)',[k for k,v in top],{'Files':[v for k,v in top]})
    return finish(output,figures,'Research source schema inspection',['Only file types, metadata structures and archive member names are inspected. No archive is extracted, no JavaScript, pickle or downloaded script is executed. Compressed TAR inspection stops before passing 2 GiB of listed payload.','This is a bounded structural survey, not a checksum inventory, sign catalogue, or rights review.'],{'source':str(source),'files_seen':len(entries),'metadata_inspected':len(descriptions),'file_limit_reached':truncated,'metadata_limit_reached':len(descriptions)>=max_metadata,'errors':len(errors),'code_sha256':digest(__file__)})


def main():
    """Inspect an explicitly selected local directory or archive."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-files',type=int,default=50000);parser.add_argument('--max-metadata',type=int,default=100)
    args=parser.parse_args();analyse(args.source,args.output,args.max_files,args.max_metadata)


if __name__=='__main__':
    main()
