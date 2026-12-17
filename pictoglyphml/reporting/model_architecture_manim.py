"""Manim scenes driven by the offline checkpoint configuration report."""
import json
import os
from pathlib import Path

from manim import Arrow, DOWN, Group, RoundedRectangle, Scene, Text, UP, VGroup, WHITE, FadeIn, Create

BACKGROUND = '#f4f6f5'
INK = '#24363b'
TEAL = '#346d63'
GOLD = '#ad8d47'


def report():
    path = Path(os.environ.get('PICTOGLYPH_ARCHITECTURE_REPORT', 'research/experiments/model-architecture.json'))
    data = json.loads(path.read_text(encoding='utf-8'))
    if data['configuration_origin'] != 'PINNED_LOCAL_HUB_CACHE':
        raise ValueError('Render dissertation figures from the pinned cache configuration report only')
    return data


def node(title, detail, color=TEAL, width=5.8):
    labels = VGroup(Text(title, color=INK, font_size=27, weight='SEMIBOLD'), Text(detail, color=INK, font_size=20)).arrange(DOWN, buff=.08)
    if labels.width > width-.35:
        labels.scale_to_fit_width(width-.35)
    rectangle = RoundedRectangle(width=width, height=.74, corner_radius=.12, stroke_color=color, stroke_width=2, fill_color=WHITE, fill_opacity=1)
    return VGroup(rectangle, labels.move_to(rectangle))


def layout(scene, heading, subtitle, rows):
    scene.camera.background_color = BACKGROUND
    title = Text(heading, color=INK, font_size=36, weight='SEMIBOLD').to_edge(UP, buff=.28)
    caption = Text(subtitle, color=TEAL, font_size=19).next_to(title, DOWN, buff=.12)
    boxes = VGroup(*rows).arrange(DOWN, buff=.23)
    if boxes.height > 5.55:
        boxes.scale_to_fit_height(5.55)
    boxes.next_to(caption, DOWN, buff=.22)
    arrows = VGroup(*(Arrow(a.get_bottom(), b.get_top(), buff=.035, stroke_width=2, color=TEAL, max_tip_length_to_length_ratio=.38) for a,b in zip(boxes, list(boxes)[1:])))
    scene.add(title,caption)
    for i, box in enumerate(boxes):
        if i:
            scene.play(Create(arrows[i-1]), run_time=.16)
        scene.play(FadeIn(box), run_time=.25)
    scene.wait(1)


class SigLIP2VisionEncoder(Scene):
    def construct(self):
        r = report(); v = r['vision']; h = v['hidden_size']; p = v['patch_size']
        layout(self, 'SigLIP 2 visual encoder', 'Frozen pretrained model | PictoGlyph visual retrieval', [node('RGB sign crop', f'{p} × {p} adaptive image patches'), node('Patch projection + position', f'{v["flattened_rgb_patch"]} → {h} features per token'), node('Transformer encoder', f'{v["num_hidden_layers"]} blocks · {v["num_attention_heads"]} attention heads per block'), node('Final layer normalisation', f'{h} features per token'), node('Attention pooling head', 'Learned query aggregates visual tokens'), node('Visual embedding', f'{r["output_dimension"]} features · no new model training', GOLD)])


class SigLIP2DenseBlock(Scene):
    def construct(self):
        r = report(); v = r['vision']; h = v['hidden_size']; m = v['intermediate_size']
        layout(self, 'Inside one transformer block', f'Repeated {v["num_hidden_layers"]} times | residual connections preserve token width', [node('Layer normalisation', f'Token width {h}'), node('Multi-head self-attention', f'{v["num_attention_heads"]} heads × {v["attention_head_dimension"]} features; output {h}'), node('Residual addition + layer normalisation', 'Add original block input before second normalisation'), node('Dense expansion', f'{h} → {m} · {v["activation"]}', GOLD), node('Dense contraction', f'{m} → {h}', GOLD), node('Residual addition', f'Add post-attention representation · output {h}')])
