import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

DEFAULT_OUTPUT_ROOT = Path('/mnt/i/PictoGlyph/deep-learning-model')
OUTPUT_ROOT_ENV = 'PG_DEEP_LEARNING_OUTPUT_ROOT'
RUNS_DIRECTORY = 'runs'
TENSORBOARD_DIRECTORY = 'tensorboard'
OPTIMISATION_DIRECTORY = 'optimisation'
GRAPH_DIRECTORY = 'knowledge-graph'
GRAPH_FILENAME = 'learning.sqlite3'
DEFAULT_SEED = 17
DEFAULT_BATCH_SIZE = 32
DEFAULT_CPU_THREADS = 2
DEFAULT_EARLY_STOP_PATIENCE = 5
DEFAULT_LR_PATIENCE = 2
DEFAULT_LR_FACTOR = 0.5
DEFAULT_SNAPSHOT_INTERVAL = 5
DEFAULT_HISTOGRAM_INTERVAL = 5
DEFAULT_MAX_GRAD_NORM = 1.0
RETRIEVAL_BATCH_SIZE = 128
RETRIEVAL_TOP_K = 5
GRAPH_NEIGHBOURS = 3
OCCLUSION_FRACTIONS = (0., .1, .2, .3, .5)
EVALUATION_SEED_OFFSET = 197
MAX_IMAGE_PIXELS = 60_000_000
REVIEW_IMAGE_SIZE = 600
REVIEW_API_HOST = '127.0.0.1'
REVIEW_API_PORT = 8002
REVIEW_TOKEN_ENV = 'PG_LEARNING_TOKEN'
ARCHITECTURES = ('cnn', 'vit', 'hybrid')
IMAGE_VARIANTS = ('rgb', 'gray')
TRAIN_PARTITION = 'train'
VALIDATION_PARTITION = 'validation'
TEST_PARTITION = 'test'
DEFAULT_SPECIALIST_INTS = {'size':128,'width':384,'depth':8,'heads':6,'embedding':256,'expansion':4,'epochs':20,'batch-size':DEFAULT_BATCH_SIZE,'seed':DEFAULT_SEED,'cpu-threads':DEFAULT_CPU_THREADS}
DEFAULT_SPECIALIST_FLOATS = {'dropout':.1,'learning-rate':.0003,'weight-decay':.01,'contrastive-weight':.4,'consistency-weight':0.,'occlusion':.15,'feedback-multiplier':3.}
COHORT_FIELDS = ('material', 'representation', 'region', 'period', 'script', 'source', 'collection')


def output_root():
    return Path(os.environ.get(OUTPUT_ROOT_ENV, str(DEFAULT_OUTPUT_ROOT))).expanduser()


def new_output(category=RUNS_DIRECTORY, prefix='specialist', root=None):
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return (Path(root) if root is not None else output_root()) / category / f'{prefix}-{timestamp}-{uuid4().hex[:12]}'
