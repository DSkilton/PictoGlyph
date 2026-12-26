from copy import copy

import optuna

from pictoglyphml.training.specialist_learning.train import parser, run
from pictoglyphml.configuration import learning as C


def main():
    p = parser()
    p.add_argument('--trials', type=int, default=30)
    args = p.parse_args()
    if args.publish or args.use_feedback or args.parent:
        p.error('Search is isolated from review publication and fine-tuning')
    if args.trials < 1:
        p.error('Positive number of trials required')
    if args.resume:
        p.error('Resume is only supported by the individual trainer')
    args.output = args.output or C.new_output(C.OPTIMISATION_DIRECTORY, 'optimize')
    args.output.mkdir(parents=True, exist_ok=False)
    study = optuna.create_study(direction='maximize', storage=f'sqlite:///{args.output.resolve() / "optuna.sqlite3"}', sampler=optuna.samplers.TPESampler(seed=args.seed), pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    def objective(trial):
        trial_args = copy(args)
        trial_args.output = args.output / f'trial-{trial.number:04d}'
        if args.tensorboard_dir is not None:
            trial_args.tensorboard_dir = args.tensorboard_dir / trial_args.output.name
        trial_args.width = trial.suggest_categorical('width', [192, 384])
        trial_args.heads = trial.suggest_categorical('heads', [6, 8, 12, 16])
        trial_args.depth = trial.suggest_categorical('depth', [4, 6, 8])
        trial_args.embedding = trial.suggest_categorical('embedding', [128, 256, 512])
        trial_args.learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
        trial_args.weight_decay = trial.suggest_float('weight_decay', 1e-4, .1, log=True)
        trial_args.dropout = trial.suggest_float('dropout', 0., .3)
        trial_args.contrastive_weight = trial.suggest_float('contrastive_weight', 0., .8)
        return run(trial_args, trial)

    study.optimize(objective, n_trials=args.trials, catch=(RuntimeError,))
    study.trials_dataframe().to_csv(args.output/'trials.csv', index=False)
    print(study.best_params)


if __name__ == '__main__':
    main()
