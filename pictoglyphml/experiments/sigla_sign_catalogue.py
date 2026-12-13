"""Stage Linear A sign cards and drawing references without executing JavaScript."""
import argparse
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from pictoglyphml.experiments.inventory_common import new_output, finish, digest, write_csv
from pictoglyphml.experiments.research_source_common import acquisition_snapshot, recheck, write_jsonl
from pictoglyphml.experiments.visualisation_charts import FigureCollection

NAMESPACE = 'linear-a:sigla:signnumber'
BASE = 'https://sigla.phis.me/'
VOID = {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}


class SignCards(HTMLParser):
    """Collect labels and image references from publisher sign-list cards."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []; self.cards = []; self.card = None

    def handle_starttag(self, tag, attrs):
        """Track the card and the nested sign number or image element."""
        a = dict(attrs); classes = set((a.get('class') or '').split())
        if 'flex-table-item' in classes:
            if self.card is not None:
                raise ValueError('Unexpected nested sign card')
            self.card = {'number': [], 'images': [], 'readings': []}
        if self.card is not None and tag == 'img' and 'sign-image-big' in classes:
            self.card['images'].append({k:a.get(k) for k in ('src','alt','title')})
        if tag not in VOID:
            self.stack.append((tag,classes))

    def handle_endtag(self, tag):
        """Complete a card when its containing element closes."""
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0] == tag:
                removed = self.stack[i:]; del self.stack[i:]
                if any('flex-table-item' in c for _,c in removed) and self.card is not None:
                    self.cards.append(self.card); self.card = None
                break

    def handle_data(self, data):
        """Preserve visible sign identifiers and reading text separately."""
        if self.card is None:
            return
        classes = set().union(*(c for _,c in self.stack)) if self.stack else set()
        if 'signnumber' in classes:
            self.card['number'].append(data)
        if classes & {'sure-reading','unsure-reading'} and data.strip():
            self.card['readings'].append({'text':data.strip(),'status':'SOURCE_UNSURE' if 'unsure-reading' in classes else 'SOURCE_SURE'})


def stage(html):
    """Return exact displayed identities and references, rejecting ambiguous cards."""
    parser = SignCards(); parser.feed(html); parser.close()
    if parser.card is not None or not parser.cards:
        raise ValueError('Incomplete or unrecognised SigLA sign-list structure')
    catalogue = []; observations = []; issues = []; seen = set()
    for index,card in enumerate(parser.cards):
        label = ' '.join(''.join(card['number']).split())
        if not label or label in seen:
            issues.append((index,label,'MISSING_OR_DUPLICATE_SIGNNUMBER')); continue
        seen.add(label)
        catalogue.append(dict(namespace=NAMESPACE,sign_id=label,script='Linear A',language=None,source_row=index,source_readings=card['readings']))
        if len(card['images'])!=1:
            issues.append((index,label,'DRAWING_REFERENCE_COUNT_NOT_ONE'))
        for j,image in enumerate(card['images']):
            src = image['src']; url = urljoin(BASE,src) if src else None
            if not url or urlsplit(url).scheme!='https' or urlsplit(url).hostname!='sigla.phis.me':
                issues.append((index,label,'DRAWING_URL_REQUIRES_REVIEW')); url=None
            observations.append(dict(namespace=NAMESPACE,sign_id=label,observation_id=f'{index}:{j}',source='SigLA sign-list',evidence_type='CATALOGUE_DRAWING_REFERENCE',identity_status='EXACT_CATALOGUE_REFERENCE',drawing_url=url,raw_reference=src,image_sha256=None,artefact_ids=[],drawing_license='CC BY-NC-SA 4.0'))
    return catalogue,observations,issues


def analyse(source,output):
    """Verify the acquired snapshot and publish a catalogue-only report."""
    source=Path(source).resolve(strict=True)
    manifest,paths,hashes=acquisition_snapshot(source,sigla=True)
    catalogue,observations,issues=stage(paths['sign-list.html'].read_text(encoding='utf-8'))
    if not catalogue:
        raise ValueError('No catalogue entries could be staged')
    output=new_output(output,source)
    write_jsonl(output/'catalogue.jsonl',catalogue);write_jsonl(output/'observations.jsonl',observations)
    write_csv(output/'issues.csv',['card_index','signnumber','reason'],issues)
    figures=FigureCollection(output)
    figures.bars('catalogue_counts','Linear A catalogue staging',['Sign identities','Drawing references','Issues'],{'Records':[len(catalogue),len(observations),len(issues)]})
    recheck(source,hashes)
    return finish(output,figures,'SigLA sign catalogue',['Drawing URLs are references, not acquired pixels or ancient occurrences. Displayed labels are not normalised to Unicode or other catalogues.','No source JavaScript executed. Language remains undeciphered.'],dict(schema_version=1,source=str(source),inputs=hashes,declared_licence=manifest['licence'],catalogue_entries=len(catalogue),observations=len(observations),issues=len(issues),code_sha256=digest(__file__)))


def main():
    """Run the local SigLA catalogue adapter."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyse(a.source,a.output)


if __name__=='__main__':
    main()
