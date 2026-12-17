import sys
import math
from pathlib import Path
from .integrity import digest

class TrainerRegistry:
    modules = {'visual': 'pictoglyphml.training.visual_research.train', 'specialist': 'pictoglyphml.training.specialist_learning.train'}
    common_parameters = {'epochs', 'batch_size', 'seed', 'learning_rate', 'patience', 'cpu_threads', 'size', 'variant'}
    specialist_parameters = {'architecture', 'contrastive_weight', 'consistency_weight', 'weight_decay', 'width', 'depth', 'heads', 'embedding'}

    def __init__(self, configuration):
        self.configuration = configuration

    def snapshot(self, trainer):
        if trainer not in self.modules:
            raise ValueError('No implemented trainer for this instruction')
        repository = self.configuration.repository
        base = repository / 'pictoglyphml'
        experiments = base / 'experiments'
        directories = [base / 'training/visual_research', base / 'training/queue']
        if trainer == 'specialist':
            directories.append(base / 'training/specialist_learning')
        files = [base / 'configuration/learning.py', base / 'models/visual.py', base / 'models/__init__.py']
        if trainer == 'specialist':
            files.append(base / 'models/specialist.py')
        for directory in directories:
            files.extend(sorted(directory.glob('*.py')))
        for path in (base / '__init__.py', experiments / '__init__.py', base / 'training/__init__.py'):
            if path.is_file():
                files.append(path)
        entry = repository.joinpath(*self.modules[trainer].split('.')).with_suffix('.py')
        if not entry.is_file() or not files[0].is_file():
            raise ValueError(f'Trainer or constants missing: {entry}')
        return {str(path.relative_to(repository)): digest(path) for path in sorted(set(files))}

    def validate_parameters(self, trainer, parameters):
        if not isinstance(parameters, dict):
            raise ValueError('Parameters must be a JSON object')
        if trainer is None:
            if parameters:
                raise ValueError('A trainer is required for executable parameters')
            return
        if trainer not in self.modules:
            raise ValueError('Unsupported trainer')
        allowed = self.common_parameters | (self.specialist_parameters if trainer == 'specialist' else {'embedding_dim'})
        if set(parameters) - allowed:
            raise ValueError('Unsupported trainer parameters')
        for name, value in parameters.items():
            if name in {'architecture', 'variant'}:
                choices = {'cnn', 'vit', 'hybrid'} if name == 'architecture' else {'rgb', 'gray'}
                if value not in choices:
                    raise ValueError(f'Invalid {name}')
            elif name in {'learning_rate', 'contrastive_weight', 'consistency_weight', 'weight_decay'}:
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (name == 'learning_rate' and value == 0):
                    raise ValueError(f'Invalid {name}')
            elif type(value) is not int or value < (0 if name == 'seed' else 1):
                raise ValueError(f'Invalid {name}')
        if parameters.get('batch_size', 32) < 2 or parameters.get('size', 96) < 32:
            raise ValueError('Batch size must be at least 2 and image size at least 32')

    def command(self, job):
        if job.trainer not in self.modules or not job.approval:
            raise ValueError('No approved trainer')
        self.validate_parameters(job.trainer, job.parameters)
        approval = job.approval
        output = self.configuration.checkpoints / job.id
        command = [sys.executable, '-B', '-u', '-m', self.modules[job.trainer], '--manifest', approval['manifest'], '--image-root', approval['image_root'], '--release-sha256', approval['manifest_sha256'], '--output', str(output), '--device', 'cuda:0', '--tensorboard']
        if job.trainer == 'specialist':
            command.extend(['--graph', str(self.configuration.directory / 'learning.sqlite3'), '--tensorboard-dir', str(self.configuration.root / 'tensorboard' / job.id)])
        for key, value in job.parameters.items():
            if type(value) not in (int, float, str):
                raise ValueError('Invalid parameter value')
            command.extend(['--' + key.replace('_', '-'), str(value)])
        return command, output
