"""Optional Manim scenes for conceptual architecture illustrations, not numerical results."""
from manim import Scene, Text, RoundedRectangle, VGroup, Arrow, Line, Create, FadeIn, WHITE, config
import numpy as np

from pictoglyphml.reporting.dissertation_figures import DIAGRAMS


class ConceptualScene(Scene):
    diagram = 'research_pipeline'

    def construct(self):
        self.camera.background_color = WHITE
        spec = DIAGRAMS[self.diagram]
        title = Text(spec['title'], font_size=30, color='#24373c').to_edge(np.array([0, 1, 0]), buff=.35)
        width, height = config.frame_width, config.frame_height
        nodes = []
        for x,y,label in spec['nodes']:
            centre = np.array([(x-.5)*width*.95,(y-.5)*height*.78-.25,0])
            box = RoundedRectangle(width=width*.177,height=height*.17,corner_radius=.12,stroke_color='#28566a',stroke_width=2,fill_color='#edf2f3',fill_opacity=1).move_to(centre)
            text = Text(label,font_size=17,color='#24373c',line_spacing=.8)
            if text.width>box.width*.86:text.scale_to_fit_width(box.width*.86)
            if text.height>box.height*.8:text.scale_to_fit_height(box.height*.8)
            text.move_to(box);nodes.append(VGroup(box,text))
        arrows=[]
        for a,b in spec['edges']:
            start,end=nodes[a][0],nodes[b][0]
            if self.diagram=='relationship_architecture' and (a,b)==(2,6):
                p=start.get_bottom();q=end.get_bottom();bottom=min(p[1],q[1])-.32
                first=np.array([p[0],bottom,0]);last=np.array([q[0],bottom,0]);arrows.append(VGroup(Line(p,first,color='#53666a',stroke_width=2),Line(first,last,color='#53666a',stroke_width=2),Arrow(last,q,buff=0,color='#53666a',stroke_width=2,max_tip_length_to_length_ratio=.25)));continue
            direction=end.get_center()-start.get_center();arrows.append(Arrow(start.get_boundary_point(direction),end.get_boundary_point(-direction),buff=.045,color='#53666a',stroke_width=2,max_tip_length_to_length_ratio=.24))
        self.add(title)
        self.play(*[FadeIn(node) for node in nodes],run_time=1)
        self.play(*[Create(arrow) for arrow in arrows],run_time=1)
        self.wait(.5)


class ResearchPipeline(ConceptualScene):
    diagram = 'research_pipeline'


class FusionArchitecture(ConceptualScene):
    diagram = 'fusion_architecture'


class RelationshipArchitecture(ConceptualScene):
    diagram = 'relationship_architecture'


class ObservationEvidence(ConceptualScene):
    diagram = 'observation_evidence'
