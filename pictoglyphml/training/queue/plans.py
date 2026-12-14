PLAN = [
    ('modern-cnn', 'Modern-only visual baseline', 'Approved local modern sign crops; grouped split; balance scripts and classes.', 'visual', [], {'epochs': 20, 'batch_size': 32, 'seed': 17}),
    ('ancient-cnn', 'Ancient-only visual baseline', 'Approved ancient sign crops; frozen ancient evaluation cohort; preserve MMM holdout.', 'visual', [], {'epochs': 20, 'batch_size': 32, 'seed': 17}),
    ('joint-cnn', 'Joint modern and ancient visual baseline', 'Same architecture, fixed ancient evaluation set; matched training budget.', 'visual', [], {'epochs': 20, 'batch_size': 32, 'seed': 17}),
    ('historical-hybrid', 'Historical specialist hybrid baseline', 'Verified cuneiform and hiragana observations; exclude Other; grouped by work/tablet.', 'specialist', [], {'epochs': 20, 'batch_size': 16, 'seed': 17, 'architecture': 'hybrid', 'contrastive_weight': 0.0, 'consistency_weight': 0.0}),
    ('historical-contrastive', 'Historical supervised contrastive comparison', 'Same historical cohort and split as hybrid baseline; measure identity retrieval.', 'specialist', ['historical-hybrid'], {'epochs': 20, 'batch_size': 16, 'seed': 17, 'architecture': 'hybrid', 'contrastive_weight': 0.4, 'consistency_weight': 0.0}),
    ('historical-consistency', 'Historical artificial augmentation consistency', 'Same historical cohort and split; compare with contrastive-only control.', 'specialist', ['historical-contrastive'], {'epochs': 20, 'batch_size': 16, 'seed': 17, 'architecture': 'hybrid', 'contrastive_weight': 0.4, 'consistency_weight': 0.1}),
    ('embedding-baseline', 'Frozen SigLIP2 learned projection', 'Implement approved embedding-cohort adapter and fixed retrieval evaluation; no test fitting.', None, [], {}),
    ('modern-to-ancient', 'Modern-to-historical-to-ancient continual learning', 'Implement release-aware checkpoint transfer, class expansion and training-only replay; same ancient test set as controls.', None, ['modern-cnn', 'ancient-cnn', 'joint-cnn'], {}),
    ('natural-pairs', 'Cuneiform natural photo/sketch consistency', 'Verify same-occurrence pairs; implement paired sampling and leakage-safe evaluation.', None, ['historical-contrastive'], {}),
    ('multimodal-fusion', 'Visual and context fusion comparison', 'Implement approved metadata adapter; exclude identity/target leakage and source identifiers from predictive features; compare visual-only.', None, [], {}),
    ('hierarchical-pooling', 'Hierarchical mean pooling comparison', 'Verify group hierarchy and compare mean, attention and Deep Sets under identical splits.', None, [], {}),
    ('optimiser-comparison', 'Controlled optimiser comparison', 'Implement configurable optimiser; compare AdamW, Adam and SGD with matched search budgets.', None, [], {}),
]
