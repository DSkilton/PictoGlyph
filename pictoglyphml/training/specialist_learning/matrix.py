import json
from copy import copy

from pictoglyphml.training.specialist_learning.train import parser, run
from pictoglyphml.configuration import learning as C


CASES = {
    'cnn': {'architecture':'cnn'},
    'vit': {'architecture':'vit'},
    'hybrid': {'architecture':'hybrid'},
    'heads-8': {'architecture':'hybrid','heads':8},
    'heads-12': {'architecture':'hybrid','heads':12},
    'heads-16': {'architecture':'hybrid','heads':16},
    'embedding-128': {'architecture':'hybrid','embedding':128},
    'embedding-512': {'architecture':'hybrid','embedding':512},
    'classification-only': {'architecture':'hybrid','contrastive_weight':0.,'consistency_weight':0.},
    'instance-consistency': {'architecture':'hybrid','consistency_weight':.1},
}


def main():
    p = parser()
    p.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    p.add_argument('--seeds', nargs='+', type=int, default=[17])
    args = p.parse_args()
    if args.publish or args.use_feedback or args.parent:
        p.error('Architecture matrix must not publish or use review feedback')
    if args.width % 48 or args.heads != 6:
        p.error('Use width divisible by 48 and baseline heads=6 for this matrix')
    if args.resume:
        p.error('Resume is only supported by the individual trainer')
    args.output = args.output or C.new_output(C.OPTIMISATION_DIRECTORY, 'matrix')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'matrix.jsonl').open('x') as ledger:
        for case in args.cases:
            for seed in args.seeds:
                cfg = copy(args)
                cfg.output = args.output/f'{case}-seed-{seed}'
                cfg.seed = seed
                if args.tensorboard_dir is not None:
                    cfg.tensorboard_dir = args.tensorboard_dir / cfg.output.name
                for key, value in CASES[case].items():
                    setattr(cfg, key, value)
                try:
                    result = {'case':case,'seed':seed,'objective':run(cfg),'status':'COMPLETED'}
                except Exception as exc:
                    result = {'case':case,'seed':seed,'status':'FAILED','error':str(exc)}
                ledger.write(json.dumps(result)+'\n'); ledger.flush()


if __name__ == '__main__':
    main()
