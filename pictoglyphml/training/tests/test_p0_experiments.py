import csv
import json

import numpy as np
import pytest

from pictoglyphml.training.p0_experiments import EXISTING, NEW, register, digest, overlap_report, retrieval_summary, robustness_report
from pictoglyphml.analysis.embedding_geometry import sample_validation, load_vectors, project, write_plot
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.repository import SQLiteJobRepository
from pictoglyphml.training.queue.models import JobStatus


def test_register_preserves_history(tmp_path):
    config = QueueConfiguration(tmp_path, tmp_path)
    repo = SQLiteJobRepository(config)
    repo.seed()
    for job in ('modern-specialist-cnn','modern-specialist-consistency'):
        repo.add(job, job, 'Existing', 11)
    before = {j: repo.show(j) for j in EXISTING}
    register(config)
    assert not set(j[0] for j in NEW) & {r['id'] for r in repo.list()}
    register(config, True)
    register(config, True)
    assert all(repo.get(j[0]).status == JobStatus.PLANNED for j in NEW)
    assert {j: repo.show(j) for j in EXISTING} == before
    assert not repo.ready_jobs()


def test_missing_queue(tmp_path):
    with pytest.raises(ValueError, match='Existing queue missing'):
        register(QueueConfiguration(tmp_path, tmp_path), True)


def test_existing_conflict(tmp_path):
    config = QueueConfiguration(tmp_path, tmp_path)
    repo = SQLiteJobRepository(config)
    repo.seed()
    for job in ('modern-specialist-cnn','modern-specialist-consistency'):
        repo.add(job, job, 'Existing', 11)
    repo.add(NEW[0][0], 'Different', 'Different', 13)
    with pytest.raises(ValueError, match='differs'):
        register(config, True)
    assert NEW[1][0] not in {r['id'] for r in repo.list()}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_overlap_stratification(tmp_path):
    root = tmp_path
    manifest = root/'releases/modern-v1-approved/manifest.csv'
    write_csv(manifest, [{'id':i,'partition':p,'label':'A'} for i,p in [('t','train'),('a','validation'),('b','validation'),('z','test')]])
    sha = digest(manifest)
    model = root/'checkpoints/modern-cnn'
    write_json(model/'status.json', {'epochs_completed':20,'test_evaluated':False})
    (model/'best.pt').write_bytes(b'checkpoint')
    evaluation = model/'validation-epoch-20'
    rankings = [{'query_id':i,'label':'A','top_id':'t','rank':r} for i,r in [('a',1),('b',3)]]
    write_csv(evaluation/'rankings.csv', rankings)
    write_json(evaluation/'metrics.json', {**retrieval_summary(rankings),'manifest_sha256':sha,'query_partition':'validation','reference_partition':'train','unsupported_queries':0,'checkpoint_sha256':digest(model/'best.pt')})
    overlap = root/'overlap'
    write_json(overlap/'summary.json', {'manifest_sha256':sha,'test_images_read':0,'dhash_threshold':4,'validation_near_hash_candidates':1})
    write_csv(overlap/'nearest-review.csv', [{'validation_id':i,'validation_label':'A','train_id':'t','train_label':'A','dhash_distance':d,'review_candidate':f} for i,d,f in [('a',2,'True'),('b',9,'False')]])
    report = overlap_report(root, overlap)
    assert report['flagged']['top_1'] == 1
    assert report['unflagged']['top_1'] == 0
    assert report['unflagged']['mrr'] == pytest.approx(1/3)
    write_json(overlap/'summary.json', {'manifest_sha256':sha,'test_images_read':1})
    with pytest.raises(ValueError, match='scope'):
        overlap_report(root, overlap)


def test_geometry_sample_and_pca(tmp_path):
    rows = [{'id':str(i),'partition':'validation' if i < 12 else 'test','label':str(i%2)} for i in range(14)]
    sample = sample_validation(rows, 4, 17)
    assert len(sample)==8 and sample==sample_validation(rows,4,17)
    assert all(int(i)<12 for i,_ in sample)
    path = tmp_path/'v.npz'
    np.savez(path, ids=np.array([str(i) for i in range(12)]), vectors=np.random.default_rng(17).normal(size=(12,5)))
    vectors = load_vectors(path,'vectors',sample,{str(i) for i in range(12)})
    assert np.allclose(np.linalg.norm(vectors,axis=1),1)
    coords, details = project(vectors,'pca',3,17)
    assert coords.shape == (8,3)
    assert len(details['explained_variance_ratio']) == 3
    write_plot(tmp_path/'pca.html',coords,sample,'Test')
    assert (tmp_path/'pca.html').stat().st_size > 1000
    with pytest.raises(ValueError):
        load_vectors(path,'vectors',sample,{str(i) for i in range(14)})


def test_robustness_report(tmp_path):
    manifest = tmp_path/'releases/modern-v1-approved/manifest.csv'
    write_csv(manifest, [{'id':'a','partition':'train','label':'A'}])
    for name, acc in [('modern-specialist-cnn', .8), ('modern-specialist-consistency', .85)]:
        model = tmp_path/'checkpoints'/name
        write_json(model/'configuration.json', {'release_sha256':digest(manifest),'seed':17,'batch_size':32,'variant':'rgb','model':{'architecture':'cnn'},'occlusion':.2,'contrastive_weight':0})
        (model/'best.pt').write_bytes(name.encode())
        write_json(model/'status.json', {'best_epoch':20,'test_evaluated':False,'checkpoint_sha256':digest(model/'best.pt'),'occlusion':{'0.0':{'accuracy':acc,'macro_accuracy':acc,'mrr':acc,'retrieval_top5':.9,'supported':10,'total':10}}})
    result = robustness_report(tmp_path)
    assert result['consistency_minus_specialist']['0.0']['accuracy'] == pytest.approx(.05)
    (tmp_path/'checkpoints/modern-specialist-cnn/best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checkpoint'):
        robustness_report(tmp_path)


def test_tsne_projection():
    from threadpoolctl import threadpool_limits
    vectors = np.random.default_rng(17).normal(size=(20,5))
    with threadpool_limits(limits=2):
        coords, _ = project(vectors,'tsne',2,17)
    assert coords.shape == (20,2)
    assert np.isfinite(coords).all()
