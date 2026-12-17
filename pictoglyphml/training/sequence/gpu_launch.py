import sys

from pictoglyphml.training.queue import QueueConfiguration, GPUResourceManager
from .pilot import main

if __name__ == '__main__':
    if '--device' not in sys.argv or sys.argv[sys.argv.index('--device') + 1:sys.argv.index('--device') + 2] != ['cuda']:
        raise SystemExit('GPU launch requires --device cuda')
    configuration = QueueConfiguration.defaults()
    with GPUResourceManager(configuration).acquire():
        main()
