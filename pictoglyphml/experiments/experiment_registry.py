"""Define approved experiments and their estimated resource requirements."""

from pathlib import Path

EXPERIMENTS = Path('/mnt/e/ml/experiments/pictoglyph')
GEOMETRY = ('geometry_analysis', 'feature_analysis', 'dataset_profiler', 'dataset_balance_analysis', 'dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting', 'visualisation_charts')
REGISTRY = {
    'smoke': (None, (), ()),
    'visualise-results': ('experiment_visualisation', ('experiment_visualisation', 'visualisation_charts'), ('source',)),
    'feature-analysis': ('feature_analysis', ('feature_analysis', 'dataset_profiler', 'dataset_balance_analysis', 'dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('spatial', 'partitions')),
    'dataset-balance': ('dataset_balance_analysis', ('dataset_balance_analysis', 'dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('pilot', 'spatial', 'partitions')),
    'dataset-profile': ('dataset_profiler', ('dataset_profiler', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('input',)),
    'curriculum-difficulty': ('curriculum_difficulty_analysis', ('curriculum_difficulty_analysis', 'experiment_reporting'), ('input',)),
    'dataset-partitioning': ('dataset_partitioning', ('dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('spatial', 'curriculum')),
    'pca': ('principal_component_analysis', (*GEOMETRY, 'principal_component_analysis'), ('spatial', 'partitions')),
    'feature-clustering': ('feature_clustering', (*GEOMETRY, 'feature_clustering'), ('spatial', 'partitions')),
    'embedding-visualisation': ('embedding_visualisation', ('embedding_visualisation', 'geometry_analysis', 'feature_analysis', 'dataset_profiler', 'dataset_balance_analysis', 'dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting', 'visualisation_charts'), ('source',)),
    'outlier-review': ('annotation_outlier_review', (*GEOMETRY, 'annotation_outlier_review'), ('spatial', 'partitions')),
}
MODULE_DOMAINS = {'experiment_visualisation': 'reporting', 'principal_component_analysis': 'analysis', 'feature_clustering': 'analysis'}


def module_path(name):
    return f'pictoglyphml.{MODULE_DOMAINS.get(name, "experiments")}.{name}'


DEFAULT_INPUTS = {'source': None, 'pilot': EXPERIMENTS / 'e05-meh-v1.1', 'partitions': EXPERIMENTS / 'e06a-dataset-partitioning-v1', 'input': EXPERIMENTS / 'e05b-spatial-complexity-v1', 'spatial': EXPERIMENTS / 'e05b-spatial-complexity-v1', 'curriculum': EXPERIMENTS / 'e05c-curriculum-difficulty-v1'}
AUTO_RENDER = {'feature-analysis', 'dataset-balance', 'dataset-profile', 'curriculum-difficulty', 'dataset-partitioning'}


def resources(kind):
    """Return estimated CPU slots and memory MiB, not enforced memory limits."""
    if kind == 'smoke':
        return 1, 128
    if kind in ('embedding-visualisation', 'feature-clustering'):
        return 1, 3072
    return 1, 2048
