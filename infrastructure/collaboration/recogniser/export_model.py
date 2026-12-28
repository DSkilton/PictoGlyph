import argparse
import csv
import importlib.util
import json
import tempfile
from itertools import chain, zip_longest
from pathlib import Path

import numpy as np
import onnx
import torch

from recogniser_model import Classifier, FORMAT, SIZE, digest, validate_labels


def metadata(root, name):
    return json.loads((root / name).read_text(encoding='utf-8'))


def check_release(manifest, release_sha256, run, summary, cohort):
    saved = run / 'development_cohort.csv'
    if digest(manifest) != release_sha256 or digest(saved) != summary['cohort_sha256']:
        raise ValueError('Manifest or cohort checksum mismatch')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    keys = ('id', 'sha256', 'label', 'group', 'partition')
    for row in records:
        for key in keys:
            row[key] = row[key].strip()
        row['sha256'] = row['sha256'].lower()
        if row['partition'] not in ('train', 'validation', 'test'):
            raise ValueError('Unexpected release partition')
        if row['partition'] != 'test' and row['training_approved'].strip().lower() != 'true':
            raise ValueError('Unapproved training or validation row')
    train = [row for row in records if row['partition']=='train' and row['label']]
    valid = [row for row in records if row['partition']=='validation']
    if not valid or cohort['supervised_train'] != len(train) or cohort['validation'] != len(valid):
        raise ValueError('Expected a full development run')
    with saved.open(encoding='utf-8-sig', newline='') as stream:
        for row, expected in zip_longest(csv.DictReader(stream), chain(train, valid)):
            if row is None or expected is None or any(row[key] != expected[key] for key in keys):
                raise ValueError('Saved classifier cohort differs from approved development split')
    labels = sorted({row['label'] for row in train})
    validate_labels(labels)
    if cohort['classes'] != {label:i for i,label in enumerate(labels)}:
        raise ValueError('Incorrect class ordering')
    return labels


def load_classifier(args):
    run = args.classifier
    config = metadata(run, 'configuration.json')
    cohort = metadata(run, 'cohort.json')
    summary = metadata(run, 'summary.json')
    status = metadata(run, 'status.json')
    if (config['command'] != 'vision' or config['size'] != SIZE or config['seed'] != 17
            or status['status'] != 'COMPLETED' or summary['status'] != 'COMPLETED_DEVELOPMENT'
            or any(row.get('reserved_test_evaluated') is not False for row in (config,summary,status))):
        raise ValueError('Expected the completed development-only full-size64-s17 vision run')
    if config['release_sha256'] != args.release_sha256 or summary['release_sha256'] != args.release_sha256:
        raise ValueError('Classifier release differs from approved release')
    if args.manifest.parent.name != 'hiragana-v1-approved':
        raise ValueError('This exporter only supports the approved Hiragana release')
    labels = check_release(args.manifest, args.release_sha256, run, summary, cohort)
    source = args.research_root / 'pictoglyphml/experiments/pg_extended_research/baseline.py'
    if digest(source) != cohort['baseline_code_sha256']:
        raise ValueError('Use the exact baseline.py that trained this model')
    spec = importlib.util.spec_from_file_location('pictoglyph_baseline', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.GlyphCNN(len(labels), config['embedding_dim'])
    weights = run / 'best.pt'
    checkpoint = digest(weights)
    if args.checkpoint_sha256 and checkpoint != args.checkpoint_sha256:
        raise ValueError('Checkpoint digest mismatch')
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.eval(), labels, checkpoint


class Scores(torch.nn.Module):
    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, image):
        return self.classifier(image)[0]


def export(args):
    torch.set_num_threads(1)
    classifier, labels, checkpoint = load_classifier(args)
    model = Scores(classifier).eval()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a fresh output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging, torch.no_grad():
        bundle = Path(staging)
        weights = bundle / 'model.onnx'
        generator = torch.Generator().manual_seed(17)
        inputs = [torch.zeros(1,3,SIZE,SIZE), torch.ones(1,3,SIZE,SIZE)]
        inputs += [torch.rand((1,3,SIZE,SIZE), generator=generator) for _ in range(4)]
        torch.onnx.export(model, inputs[0], str(weights), input_names=['image'], output_names=['logits'],
                          opset_version=17, dynamo=False, external_data=False)
        network = onnx.load(weights)
        onnx.helper.set_model_props(network, {'labels':json.dumps(labels, ensure_ascii=True)})
        onnx.checker.check_model(network)
        onnx.save(network, weights)
        info = {'format':FORMAT, 'script':'Hiragana', 'labels':labels, 'modelSha256':digest(weights),
                'checkpointSha256':checkpoint, 'releaseSha256':args.release_sha256}
        (bundle / 'model.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
        exported = Classifier(bundle)
        for item in inputs:
            np.testing.assert_allclose(exported.logits(item.numpy()), model(item).numpy()[0], rtol=1e-4, atol=2e-5)
        bundle.rename(output)
    return dict(exported.identity, classes=len(labels), checkpointSha256=checkpoint, parityInputs=len(inputs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export the trusted development Hiragana classifier for private CPU inference.')
    parser.add_argument('--classifier', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--release-sha256', required=True)
    parser.add_argument('--research-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256')
    print(json.dumps(export(parser.parse_args()), indent=2))
