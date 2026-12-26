from contextlib import contextmanager, ExitStack
import fcntl

class ResourceBusy(RuntimeError):
    pass

class GPUResourceManager:
    def __init__(self, configuration):
        self.configuration = configuration

    @contextmanager
    def acquire(self):
        with ExitStack() as stack:
            descriptors = []
            for path in self.configuration.gpu_locks:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(path.open('a'))
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ResourceBusy(f'GPU lock held: {path}') from exc
                descriptors.append(stream.fileno())
            yield tuple(descriptors)
