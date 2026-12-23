# Post-submission research marathon

The queue is independent of the dissertation branch and runs one GPU job at a time. All eligible original development partitions are retained except the two explicitly named training-size learning-curve arms. Validation remains fixed across arms. The reserved test images are not opened. The plan validates the exact release manifest, approval flags, unique bytes, and disjoint original groups before execution. Image hashes are checked before each training job, with progress logs; the initial check can take time on the full release.

The 23 runs comprise three AdamW baseline seeds, three lower-weight-decay AdamW seeds, three Adam-without-decay seeds, two seeds per masked/denoising/contrastive pretraining method, and single-seed GAN, pruning, resolution, embedding-dimension and learning-curve pilots. Those single-seed arms are exploratory. The first baseline exports embeddings.

## Launch

From a clean research worktree and activated environment:

    export CUDA_VISIBLE_DEVICES=0
    export ROOT=/srv/research/PictoGlyph/research
    export MARATHON="$ROOT/post-submission/full-marathon-$(date +%Y%m%d-%H%M%S)"
    python -B -m unittest pictoglyphml.experiments.pg_extended_research.tests.test_marathon -v
    python -B -u -m pictoglyphml.experiments.pg_extended_research.marathon plan \
      --manifest "$ROOT/releases/hiragana-v1-approved/manifest.csv" \
      --release-sha256 a74c9130ce7179cc1406bd6315d7d6cb148aa4914b560cd1e32529fd658907c7 \
      --image-root "$ROOT/releases/hiragana-v1-candidate" \
      --gpu-lock "$ROOT/experiments/eligible-embeddings.lock" \
      --output "$MARATHON"

Stop if the tests fail or their PyTorch test is skipped on the training machine. The plan does not train. Inspect the actual partition counts and plan:

    python -B -m pictoglyphml.experiments.pg_extended_research.marathon status --output "$MARATHON"
    nohup python -B -u -m pictoglyphml.experiments.pg_extended_research.marathon run \
      --output "$MARATHON" > "$MARATHON/queue.log" 2>&1 &
    echo $! > "$MARATHON/queue.pid"
    tail -f "$MARATHON/queue.log"

Detailed epoch progress is in the individual job log, initially:

    tail -f "$MARATHON/full-adamw-s17.log"

Ctrl+C on tail only stops viewing the log. The queue uses the existing shared GPU lock, not a new competing lock.

## Cooperative pause and resume

    touch "$MARATHON/PAUSE"
    tail --pid="$(cat "$MARATHON/queue.pid")" -f "$MARATHON/queue.log"

The trainer finishes the current epoch, atomically saves model, optimiser, scheduler (where applicable), history, best weights and Torch RNG state, then records PAUSED. The queue does not start another job. If initial image validation or final embedding export is underway, it finishes the current non-interruptible operation; final evaluation/export can complete the job rather than pause it. Wait for the process to exit before shutting down. Do not use kill -9 or delete the pause marker early.

    python -B -m pictoglyphml.experiments.pg_extended_research.marathon status --output "$MARATHON"
    rm -- "$MARATHON/PAUSE"
    nohup python -B -u -m pictoglyphml.experiments.pg_extended_research.marathon run \
      --output "$MARATHON" >> "$MARATHON/queue.log" 2>&1 &
    echo $! > "$MARATHON/queue.pid"

Resume skips completed jobs. It refuses to overwrite failed/incomplete jobs; inspect logs rather than delete results. Same code, release, hyperparameters, device type and Torch version required. Switching compatible CUDA devices is possible but cross-device numerical identity is not guaranteed. Cooperative pause is not crash recovery. Initial image verification repeats when resuming, and resumed wall time is not directly comparable to an uninterrupted benchmark. Auxiliary phases checkpoint independently and are restored before supervised training.

## CPU work, independently of the GPU

After the first baseline completes:

    python -B -u -m pictoglyphml.experiments.pg_extended_research.marathon analyse --output "$MARATHON"

Runs bounded embedding probe, compression, clustering/geometry and visualisation against verified development-only caches. It uses 10,000 training and 2,000 validation examples (or all available if fewer); it does not pretend to analyse every possible pair.

Run the existing contextual lab on the independently prepared diverse cohort while the GPU works, provided CPU and storage aren't saturated. See pg_multimodal_lab/phase2/README.md for P4–P8, bounded CATMuS and Honkoku acquisition, and the explicit external dataset review/approval gate. Dates require documented production/copy evidence; missing evidence is not invented.

## Large library gate

The 7.56 million inventory count is not an approved training cohort. The queue records BLOCKED_DATA for the eventual library stage. Do not point the supervised trainer at an inventory CSV or an archive of mixed publisher train/test images. A separate approved release with exact and perceptual duplicate/protected-data checks, rights and QA records, and scalable streaming training is needed before that stage can be executed. No original manifests, reserved images, dissertation results or production graph are modified by this queue.
