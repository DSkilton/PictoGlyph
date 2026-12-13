from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_final_error_analysis as e
from pictoglyphml.experiments import pg_dataset_integrity as d
from pictoglyphml.experiments import pg_dissertation_figures as f
from pictoglyphml.experiments import pg_research_consolidation as c


class ConsolidationTests(unittest.TestCase):
    def fixture(self, base):
        root=base/'datasets';root.mkdir();exp=base/'experiments';exp.mkdir();cache=exp/'cache';cache.mkdir();final=exp/'mmm-final-fixture';final.mkdir();rows=[]
        for i,(part,doc,symbol) in enumerate([('reference','r1','A1'),('reference','r2','G17'),('validation','v1','A1'),('validation','v1','G17'),('test','t1','A1'),('test','t1','G17'),('test','t2','A1'),('test','t2','G17')]):
            img=Image.fromarray(np.random.default_rng(i).integers(0,256,(12,12),dtype=np.uint8));path=root/f'{i}.png';img.save(path)
            rows.append(dict(partition=part,sha256=e.sha(path),source_document=doc,document_component=doc,gardiner_label=symbol,style='S1' if i%2 else 'S2',benchmark_status='ELIGIBLE',relative_path=path.name))
        e.write_csv(cache/'split.csv',rows);e.write_json(cache/'embedding_profile.json',{'example':True});spec=dict(status='FROZEN_MMM_EVALUATION_PROTOCOL',split_sha256=e.sha(cache/'split.csv'),embedding_profile_sha256=e.sha(cache/'embedding_profile.json'),reference=2,validation=2,reserved_queries=4,reserved_source_components=2,classes=['Egyptian hieroglyphs::A1','Egyptian hieroglyphs::G17'],seeds=[17,42,73],training_files={});freeze=exp/'mmm-final-fixture-freeze.json';e.write_json(freeze,spec)
        test=sorted(rows[4:],key=lambda r:r['sha256']);labels=[e.label(r) for r in test];per={}
        for seed in spec['seeds']:
            per[str(seed)]={}
            for m,ranks in [('visual',[1,2,1,2]),('fused',[1,1,1,2])]:
                per[str(seed)][m]=e.metrics(ranks,labels);e.write_csv(final/f'seed-{seed}-{m}-ranks.csv',[dict(sha256=r['sha256'],document_component=r['document_component'],source_label=lab,predicted=lab if rank==1 else next(x for x in spec['classes'] if x!=lab),rank=rank) for r,lab,rank in zip(test,labels,ranks)])
        e.write_json(final/'summary.json',dict(status='FROZEN_RESERVED_MMM_EVALUATION',freeze_sha256=e.sha(freeze),reserved_queries=4,per_seed=per,mean_across_seeds=per['17']));return root,exp,cache,final,freeze

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);root,exp,cache,final,freeze=self.fixture(base);before=e.sha(final/'summary.json');out=base/'out';result=c.execute(exp,cache,root,out,image_limit=2,bootstrap=30)
            self.assertEqual(result['final_metrics']['visual']['top_1'],.5);self.assertEqual(result['final_metrics']['fused']['top_1'],.75);self.assertEqual(before,e.sha(final/'summary.json'));self.assertEqual(result['integrity']['failures'],0);self.assertGreaterEqual(result['figures'],10);self.assertTrue((out/'figures'/'reserved_retrieval.pdf').is_file());self.assertTrue((out/'tables'/'final.tex').is_file());self.assertTrue((out/'index.html').is_file())

    def test_changed_ranks_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root,exp,cache,final,freeze=self.fixture(Path(folder));file=final/'seed-17-visual-ranks.csv';rows=e.read_csv(file);rows[0]['rank']='2';e.write_csv(file,rows)
            with self.assertRaises(ValueError):e.load_frozen(cache,final,freeze)

    def test_ambiguous_final_requires_override(self):
        with tempfile.TemporaryDirectory() as folder:
            root,exp,cache,final,freeze=self.fixture(Path(folder));second=exp/'mmm-final-second';second.mkdir();e.write_json(second/'summary.json',e.read_json(final/'summary.json'));selected,issues=c.select_runs(exp,{});self.assertNotIn('final',selected);self.assertTrue(any('ambiguous' in s for s in issues));self.assertEqual(c.select_runs(exp,{'final':final.name})[0]['final'],final)

    def test_perceptual_duplicate_and_pixel_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);root=base/'data';root.mkdir();cache=base/'cache';cache.mkdir();rgb=Image.fromarray(np.arange(144,dtype=np.uint8).reshape(12,12));p=root/'a.png';q=root/'b.bmp';rgb.save(p);rgb.save(q);rows=[]
            for part,path in [('reference',p),('test',q)]:rows.append(dict(partition=part,source_document=part,document_component=part,sha256=e.sha(path),relative_path=path.name,gardiner_label='A1',benchmark_status='ELIGIBLE'))
            e.write_csv(cache/'split.csv',rows);summary=d.audit(cache,root,base/'audit',limit=10);self.assertEqual(summary['decoded_rgb_exact_pairs'],1);self.assertEqual(summary['cross_partition_or_missing_key_conflicts'],0);self.assertEqual(len(e.read_csv(base/'audit'/'near_duplicate_candidates.csv')),1)

    def test_rank_zero_and_macro(self):
        data=e.metrics([1,2,1,0],['A','A','A','B']);self.assertAlmostEqual(data['macro_top_1'],1/3);self.assertAlmostEqual(data['mrr'],.625)

    def test_latex_escape(self):
        self.assertEqual(c.tex_escape('A&B_1%'),r'A\&B\_1\%')

    def test_source_must_not_be_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);root,exp,cache,final,freeze=self.fixture(base)
            with self.assertRaises(ValueError):c.execute(exp,cache,root,final/'new')


if __name__=='__main__':unittest.main()
