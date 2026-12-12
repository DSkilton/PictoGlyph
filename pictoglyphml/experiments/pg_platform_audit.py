"""Read-only local source inventory for PictoGlyph integration and dissertation diagrams."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path


JAVA_MAPPING = re.compile(r'@(RequestMapping|GetMapping|PostMapping|PutMapping|PatchMapping|DeleteMapping)\s*(?:\(([^\n]*)\))?')
JAVA_TYPE = re.compile(r'\b(?:class|interface|record|enum)\s+([A-Za-z_$][\w$]*)')
JAVA_RELATION = re.compile(r'@(ManyToOne|OneToMany|OneToOne|ManyToMany)\b')
JAVA_TABLE = re.compile(r'@Table\s*\(\s*name\s*=\s*"([^"]+)"')
SQL_TABLE = re.compile(r'\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w.\"]+)',re.I)


def git(project,*args):
    return subprocess.check_output(['git','-C',str(project),*args],stderr=subprocess.DEVNULL).decode('utf-8',errors='replace')


def inspect(project, output):
    project = Path(project).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists() or output == project or project.is_relative_to(output):
        raise ValueError('Choose a fresh audit output directory')
    if Path(git(project,'rev-parse','--show-toplevel').strip()).resolve() != project:
        raise ValueError('Provide the repository root')
    tracked = set(git(project,'ls-files','-z').split('\0')) - {''}
    untracked = set(git(project,'ls-files','--others','--exclude-standard','-z').split('\0')) - {''}
    sources, routes, entities, schema, tests, modules, frontend, issues = [], [], [], [], [], [], [], []
    for name in sorted(tracked|untracked):
        rel=Path(name)
        if rel.parts[0] not in {'pictoglyphapi','pictoglyphml','pictoglyphui'} or any(p in {'node_modules','build','dist','target','__pycache__','.venv','research'} for p in rel.parts):
            continue
        path=project/rel
        if not path.is_file() or path.is_symlink() or path.resolve()!=path or path.suffix not in {'.java','.py','.sql','.js','.jsx','.ts','.tsx','.json'}:
            continue
        if path.suffix=='.json' and rel.name!='package.json':
            continue
        if path.stat().st_size>2_000_000:
            issues.append({'path':name,'reason':'source exceeds audit size limit'})
            continue
        try:
            data=path.read_bytes(); code=data.decode('utf-8')
        except (OSError,UnicodeError) as exc:
            issues.append({'path':name,'reason':str(exc)});continue
        sources.append({'path':name,'tracked':name in tracked,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
        if '/src/test/' in name or rel.name.startswith('test_') or '.test.' in rel.name or '.spec.' in rel.name:
            tests.append({'path':name});continue
        if rel.suffix=='.java':
            typ=JAVA_TYPE.search(code); klass=typ.group(1) if typ else rel.stem
            if re.search(r'@(?:RestController|Controller)\b',code):
                for match in JAVA_MAPPING.finditer(code):
                    routes.append({'language':'Java','path':name,'line':code.count('\n',0,match.start())+1,'mapping':match.group(1),'expression':(match.group(2) or '').strip(),'scope':'annotation; combine class and method mappings manually'})
            if re.search(r'@Entity\b',code):
                table=JAVA_TABLE.search(code)
                entities.append({'path':name,'class':klass,'explicit_table':table.group(1) if table else '', 'relationship_annotations':';'.join(JAVA_RELATION.findall(code))})
            modules.append({'path':name,'name':klass,'kind':'java'})
        elif rel.suffix=='.sql':
            for match in SQL_TABLE.finditer(code):
                schema.append({'path':name,'table':match.group(1),'line':code.count('\n',0,match.start())+1})
        elif rel.suffix=='.py':
            try:
                tree=ast.parse(code)
            except SyntaxError as exc:
                issues.append({'path':name,'reason':f'Python parse error at line {exc.lineno}'});continue
            for node in ast.walk(tree):
                if isinstance(node,ast.ClassDef):
                    modules.append({'path':name,'name':node.name,'kind':'python class'})
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    for dec in node.decorator_list:
                        if isinstance(dec,ast.Call) and isinstance(dec.func,ast.Attribute) and dec.func.attr in {'get','post','put','patch','delete','api_route','websocket'} and dec.args:
                            first=dec.args[0]
                            if isinstance(first,ast.Constant) and isinstance(first.value,str):
                                routes.append({'language':'Python','path':name,'line':dec.lineno,'mapping':dec.func.attr,'expression':first.value,'scope':'decorator candidate; router prefix not resolved'})
        elif rel.parts[0]=='pictoglyphui':
            frontend.append({'path':name,'kind':rel.suffix})
    output.mkdir(parents=True,exist_ok=False)
    datasets={'sources':(sources,['path','tracked','sha256','bytes']),'routes':(routes,['language','path','line','mapping','expression','scope']),'entities':(entities,['path','class','explicit_table','relationship_annotations']),'schema':(schema,['path','table','line']),'tests':(tests,['path']),'modules':(modules,['path','name','kind']),'frontend':(frontend,['path','kind']),'issues':(issues,['path','reason'])}
    for name,(rows,fields) in datasets.items():
        with (output/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    result={'status':'STATIC_LOCAL_REPOSITORY_AUDIT','head':git(project,'rev-parse','HEAD').strip(),'branch':git(project,'rev-parse','--abbrev-ref','HEAD').strip(),'dirty':bool(git(project,'status','--porcelain')),'counts':{k:len(v[0]) for k,v in datasets.items()},'observation_java_candidates':[r for r in entities if 'observation' in r['class'].casefold()],'observation_python_candidates':[r for r in modules if r['kind']=='python class' and 'observation' in r['name'].casefold()],'frozen_model_source_paths':[r['path'] for r in sources if Path(r['path']).stem in {'pg_mmm_final','pg_met_localisation','pg_relationship_learning'}],'notes':['Static inventory only; does not prove endpoints, schema, security or runtime integration work.','Includes tracked and nonignored untracked source. Does not read environment files, properties, tokens or database credentials.','Java and SQL annotations are heuristic; no live database schema introspection.','No source, database, branch or model changes.']}
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    links=''.join(f'<li><a href="{name}.csv">{html.escape(name.replace("_"," ").title())}</a> — {len(rows)} entries</li>' for name,(rows,_) in datasets.items())
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PictoGlyph integration audit</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:16px;color:#243e45}pre{white-space:pre-wrap;overflow-wrap:anywhere}li{padding:6px}</style><h1>PictoGlyph integration audit</h1><p>Static evidence only; runtime integration not established.</p><ul>'+links+'</ul><pre>'+html.escape(json.dumps(result,indent=2))+'</pre>',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(inspect(args.project,args.output),indent=2))


if __name__=='__main__':
    main()
