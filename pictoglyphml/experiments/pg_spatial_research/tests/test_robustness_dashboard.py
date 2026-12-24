import unittest

from pictoglyphml.experiments.pg_spatial_research.robustness.dashboard import render


class DashboardTests(unittest.TestCase):
    def test_paired_review_and_escaping(self):
        case = dict(model='nca', train_steps=8, steps=16, ratio=.4, shape='square', damaged_top1=.5, mean_top1=.6,
                    mean_delta_pp=10., masked_fraction=.39, lost_ink_fraction=.42, masked_ink_iou=.28)
        original = [dict(case, group='Book <A>', n=20)]
        contrasts = [dict(case, group='Book <A>', reference='damaged', pooled_delta_pp=10.,
                          equal_group_delta_pp=9., without_group_delta_pp=-2.)]
        rows = [case, dict(case, train_steps=16, mean_delta_pp=-1.), dict(case, steps=32),
                dict(case, shape='edge', ratio=.25), dict(case, model='cnn', shape='edge', ratio=.25, mean_top1=.45)]
        gates = [dict(case, policy='margin_10', mean_accepted_changes=3., mean_changed=5., mean_fixed=2., mean_broken=0.,
                      mean_avoided_breaks=1., mean_missed_fixes=1.)]
        examples = [dict(case, image='data:image/png;base64,AAAA'), dict(case, image='http://example.org')]
        context = dict(rows=[dict(job_id='ctx-00001', status='BLOCKED_DATA', family='chronology', band=100),
                             dict(job_id='ctx-00002', status='COMPLETE', field='label', weight=0, top1=.56)])
        html = render(original, contrasts, rows, gates, examples, context, ['Review <script>'])
        for item in ('Book &lt;A&gt;', '+9.00 pp', '-2.00', 'class="down"', '32', '28.00%', 'Edge 25%', '45.00%',
                     '3.0 / 5.0', 'Gain &gt; 10 pp', '100 years', '56.00%', '1 BLOCKED_DATA', 'Review &lt;script&gt;'):
            self.assertIn(item, html)
        self.assertEqual(html.count('<img '), 1)
        self.assertNotIn('example.org', html)
        self.assertNotIn('<script', html)

    def test_retrieval_uses_40_percent_and_handles_empty_gallery(self):
        example = dict(shape='crack', ratio=.4, n=20, supported=17, clean_top1=.85,
                       damaged_top1=.4, mean_top1=.56, mean_delta_pp=16.)
        rows = [example, dict(example, ratio=.6, mean_top1=.22),
                dict(example, shape='edge', mean_top1=None, mean_delta_pp=None)]
        html = render([], [], [], [], [], {}, [], retrieval=rows)
        for item in ('Cross-manuscript retrieval', '17 / 20', '56.00%', '+16.00', 'Edge', '—'):
            self.assertIn(item, html)
        self.assertNotIn('22.00%', html)

    def test_incomplete_review(self):
        html = render([], [], [], [], [], {}, [])
        self.assertIn('VALIDATION ONLY', html)
        self.assertIn('No matching results', html)
        self.assertIn('Unavailable', html)
        self.assertIn("default-src 'none'", html)
