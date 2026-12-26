from __future__ import annotations

import math
import random
import uuid
from pathlib import Path

from .callbacks import TensorBoard


class TrainingCallbacks:
    def __init__(self, run, model, optimizer, patience=5, min_delta=0.0, scheduler=None, histogram_interval=1):
        if patience < 1 or min_delta < 0 or histogram_interval < 0:
            raise ValueError('Invalid training callback configuration')
        self.run = run
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.patience = patience
        self.min_delta = min_delta
        self.histogram_interval = histogram_interval
        self.best = float('inf')
        self.stop_best = float('inf')
        self.bad_epochs = 0
        self.last_epoch = 0
        self.best_epoch = 0
        self.best_state = None

    def _state(self, epoch, metrics, extra_state):
        import numpy as np
        import torch
        return {'epoch': epoch, 'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(), 'scheduler': self.scheduler.state_dict() if self.scheduler is not None else None, 'best': self.best, 'stop_best': self.stop_best, 'bad_epochs': self.bad_epochs, 'best_epoch': self.best_epoch, 'best_model': self.best_state, 'metrics': metrics, 'fingerprint': self.run.fingerprint, 'policy': {'patience': self.patience, 'min_delta': self.min_delta}, 'rng': {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, 'extra_state': extra_state}

    def _save(self, name, state):
        import torch
        path = self.run.directory / name
        temp = path.with_name(f'.{name}.{uuid.uuid4().hex}.tmp')
        try:
            torch.save(state, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.run.record_artifact(path, name)

    def model_graph(self, example_inputs):
        for callback in self.run.callbacks:
            if isinstance(callback, TensorBoard):
                previous = self.model.training
                try:
                    self.model.eval()
                    callback.model_graph(self.model, example_inputs)
                finally:
                    self.model.train(previous)

    def check_loss(self, loss):
        import torch
        value = loss.detach() if torch.is_tensor(loss) else loss
        if not math.isfinite(float(value)):
            self.run.event('non_finite_loss')
            raise FloatingPointError('Non-finite loss: training terminated')

    def on_epoch_end(self, epoch, metrics, extra_state=None):
        import torch
        if epoch != self.last_epoch + 1:
            raise ValueError('Epochs must be consecutive, starting at 1')
        metrics = {key: float(value) for key, value in metrics.items()}
        if 'val_loss' not in metrics or not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError('Missing or non-finite epoch metrics')
        val = metrics['val_loss']
        improved = val < self.best
        if improved:
            self.best = val
            self.best_epoch = epoch
            self.best_state = {name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()}
        if val < self.stop_best - self.min_delta:
            self.stop_best = val
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val)
            else:
                self.scheduler.step()
        self.last_epoch = epoch
        state = self._state(epoch, metrics, extra_state)
        if improved:
            self._save('best.pt', state)
        self._save('latest.pt', state)
        scalars = {**metrics, **{f'lr/group_{i}': float(group['lr']) for i, group in enumerate(self.optimizer.param_groups)}}
        self.run.event('epoch_end', step=epoch, scalars=scalars, best_epoch=self.best_epoch, bad_epochs=self.bad_epochs)
        if self.histogram_interval and epoch % self.histogram_interval == 0:
            for callback in self.run.callbacks:
                if isinstance(callback, TensorBoard):
                    callback.histograms(self.model, epoch)
        stop = self.bad_epochs >= self.patience
        if stop:
            self.run.event('early_stopping', step=epoch, best_epoch=self.best_epoch)
            self.restore_best()
        return stop

    def restore_best(self):
        if self.best_state is None:
            raise RuntimeError('No best checkpoint available')
        self.model.load_state_dict(self.best_state)
        self.run.event('best_weights_restored', best_epoch=self.best_epoch, val_loss=self.best)

    def on_train_end(self):
        self.restore_best()

    def resume(self, checkpoint, *, trusted=False):
        import numpy as np
        import torch
        if not trusted:
            raise ValueError('Only resume trusted local PyTorch checkpoints')
        checkpoint = Path(checkpoint)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state['fingerprint'] != self.run.fingerprint or state['policy'] != {'patience': self.patience, 'min_delta': self.min_delta}:
            raise ValueError('Checkpoint configuration, input or implementation differs')
        if (self.scheduler is None) != (state['scheduler'] is None):
            raise ValueError('Checkpoint scheduler differs')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state['scheduler'])
        self.best, self.stop_best, self.bad_epochs = state['best'], state['stop_best'], state['bad_epochs']
        self.best_epoch, self.last_epoch, self.best_state = state['best_epoch'], state['epoch'], state['best_model']
        random.setstate(state['rng']['python'])
        np.random.set_state(state['rng']['numpy'])
        torch.set_rng_state(state['rng']['torch'])
        if state['rng']['cuda'] is not None:
            torch.cuda.set_rng_state_all(state['rng']['cuda'])
        self.run.record_artifact(checkpoint, 'resumed_from')
        self.run.event('training_resumed', step=self.last_epoch, source=str(checkpoint))
        return self.last_epoch + 1, state['extra_state']


def make_training_callbacks(run, model, optimizer, **kwargs):
    return TrainingCallbacks(run, model, optimizer, **kwargs)
