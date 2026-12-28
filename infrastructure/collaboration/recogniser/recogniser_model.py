import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

SIZE = 64
LIMIT = 220 * 1024
FORMAT = 'pictoglyph-glyphcnn-rgb64-v1'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def preprocess(payload):
    if len(payload) > LIMIT:
        raise ValueError('Crop is too large')
    with Image.open(io.BytesIO(payload), formats=['JPEG']) as source:
        if source.width != source.height or not SIZE <= source.width <= 1024:
            raise ValueError('Expected one square crop')
        image = ImageOps.exif_transpose(source).convert('RGB')
        image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        low, high = image.convert('L').getextrema()
        if high - low < 8:
            raise ValueError('Crop has no visible contrast')
        rgb = np.asarray(image, dtype=np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None] / 255.0)


def validate_labels(labels):
    if not isinstance(labels, list) or not 3 <= len(labels) <= 4096:
        raise ValueError('Expected an ordered class map')
    if any(not isinstance(label, str) or not label.isprintable() or not label.strip() or len(label) > 96 for label in labels):
        raise ValueError('Invalid class label')
    if labels != sorted(set(labels)):
        raise ValueError('Class map must be sorted and unique')


class Classifier:
    def __init__(self, directory):
        root = Path(directory)
        details = json.loads((root / 'model.json').read_text(encoding='utf-8'))
        weights = root / 'model.onnx'
        fingerprint = digest(weights)
        if (details['format'] != FORMAT or details['script'] != 'Hiragana' or details['modelSha256'] != fingerprint
                or not all(re.fullmatch('[0-9a-f]{64}', details[k]) for k in ('checkpointSha256', 'releaseSha256'))):
            raise ValueError('Incompatible model bundle or digest mismatch')
        self.labels = details['labels']
        validate_labels(self.labels)
        self.identity = {'model':'GlyphCNN', 'version':fingerprint[:16], 'script':details['script']}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(weights.read_bytes(), sess_options=options, providers=['CPUExecutionProvider'])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != 'image' or inputs[0].shape != [1, 3, SIZE, SIZE] or inputs[0].type != 'tensor(float)':
            raise ValueError('Incompatible classifier input')
        if len(outputs) != 1 or outputs[0].name != 'logits' or outputs[0].shape != [1, len(self.labels)]:
            raise ValueError('Incompatible classifier output')
        if self.session.get_modelmeta().custom_metadata_map.get('labels') != json.dumps(self.labels, ensure_ascii=True):
            raise ValueError('Class labels do not match model')

    def logits(self, tensor):
        values = self.session.run(['logits'], {'image':tensor})[0][0]
        if not np.isfinite(values).all():
            raise RuntimeError('Invalid model output')
        return values

    def predict(self, payload):
        values = self.logits(preprocess(payload)).astype(np.float64)
        scores = np.exp(values - values.max())
        scores /= scores.sum()
        order = np.argsort(-scores, kind='stable')[:3]
        candidates = [{'label':self.labels[i], 'score':float(scores[i])} for i in order]
        return dict(self.identity, candidates=candidates)
