from dataclasses import dataclass
from pathlib import Path
import os

@dataclass(frozen=True)
class QueueConfiguration:
    root: Path
    repository: Path
    additional_locks: tuple[Path, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'root', Path(self.root).expanduser().resolve())
        object.__setattr__(self, 'repository', Path(self.repository).expanduser().resolve())
        object.__setattr__(self, 'additional_locks', tuple(Path(p).expanduser().resolve() for p in self.additional_locks))

    @classmethod
    def defaults(cls):
        repository = Path(__file__).resolve().parents[3]
        root = Path(os.environ.get('PICTOGLYPH_RESEARCH_ROOT', '/mnt/i/PictoGlyph/research'))
        return cls(root, repository)

    @property
    def directory(self):
        return self.root / 'training-queue'

    @property
    def database(self):
        return self.directory / 'jobs.sqlite3'

    @property
    def gpu_locks(self):
        locks = {self.root / 'experiments/eligible-embeddings.lock', Path.home() / '.local/state/pictoglyph/gpu0.lock', *self.additional_locks}
        legacy = self.repository / 'research/experiments/eligible-embeddings.lock'
        if legacy.is_file():
            locks.add(legacy.resolve())
        return tuple(sorted(locks))

    @property
    def checkpoints(self):
        return self.root / 'checkpoints'

    @property
    def logs(self):
        return self.root / 'logs/training'

    def initialise(self):
        if not self.root.is_dir():
            raise ValueError(f'Research root is missing: {self.root}; mount storage first')
        self.directory.mkdir(exist_ok=True)
