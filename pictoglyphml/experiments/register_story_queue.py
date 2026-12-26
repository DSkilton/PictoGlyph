"""Add one allow-listed job to the existing registry without replacing other entries."""
from pathlib import Path
import argparse
ENTRY="    'observation-learning': ('story_queue', ('story_queue', 'research_story', 'observation_downstream', 'observation_learning', 'research_common', 'observation_embeddings', 'observation_features', 'keras_fusion', 'story_persistence'), ('source',)),\n"

def register(path):
    path=Path(path); s=path.read_text(); marker='REGISTRY = {\n'
    if "'observation-learning':" in s:
        if ENTRY not in s: raise ValueError('Different registration already exists; review manually')
        return False
    if s.count(marker)!=1: raise ValueError('Registry format changed; review manually')
    candidate=s.replace(marker,marker+ENTRY);compile(candidate,str(path),'exec');path.write_text(candidate);return True
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,default=Path(__file__).with_name('experiment_registry.py'));a=p.parse_args(); print('Registered' if register(a.registry) else 'Already registered')
