import re
from datetime import datetime
from decimal import Decimal

from .files import digest, sha256
from .observations import Comparison, SCORES


def _fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError('Unexpected or missing policy fields')


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}', value):
        raise ValueError('Use opaque identifiers, without spaces or paths')
    return value


def _timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?Z', value):
        raise ValueError('Use a UTC timestamp ending in Z')
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise ValueError('Invalid UTC date or time') from None


def _revision(value, content):
    _fields(value, ('artifactId', 'versionId', 'sha256'))
    if sha256(content) != value['sha256']:
        raise ValueError('Registered revision digest differs from the prepared manifest')
    return {key: _token(part) for key, part in value.items()}


def _criteria(items):
    if not isinstance(items, list) or not items:
        raise ValueError('At least one ordered criterion is required')
    seen = set()
    for item in items:
        _fields(item, ('metric', 'direction', 'threshold'))
        metric = _token(item['metric'])
        limit = item['threshold']
        if metric in seen or metric not in (*SCORES, 'top_score_tied_queries'):
            raise ValueError('Use distinct supported validation metrics')
        seen.add(metric)
        if metric == 'top_score_tied_queries':
            if item['direction'] != 'MINIMISE' or type(limit) is not int or not 0 <= limit < 2**63:
                raise ValueError('Set a non-negative maximum tie count')
        elif (item['direction'] != 'MAXIMISE' or type(limit) not in (int, float)
              or not 0 <= limit <= 1 or Decimal(str(limit)).as_tuple().exponent < -20):
            raise ValueError('Set a minimum score between zero and one')
    return [dict(item) for item in items]


def _rank(scores, criteria):
    return tuple(-scores[c['metric']] if c['direction'] == 'MAXIMISE' else scores[c['metric']] for c in criteria)


def _review(value, winner, names):
    if value is None:
        if winner is None:
            raise ValueError('No candidate satisfies all thresholds')
        return winner, {'action': 'NONE', 'reviewerSha256': None, 'reason': None}
    _fields(value, ('action', 'reviewerSha256', 'reason', 'selectedId'))
    selected = _token(value['selectedId'])
    if selected not in names or value['action'] != ('APPROVED' if selected == winner else 'OVERRIDDEN'):
        raise ValueError('Review must identify the approved winner or a different override')
    if value['reason'] not in ('DOMAIN_REVIEW', 'SAFETY', 'COST', 'REPRODUCIBILITY'):
        raise ValueError('Use a controlled human review reason')
    return selected, {'action': value['action'], 'reviewerSha256': digest(value['reviewerSha256']), 'reason': value['reason']}


def build_decision(run: Comparison, policy: dict) -> dict:
    _fields(policy, ('decisionId', 'experimentId', 'runId', 'seed', 'actorId', 'occurredAt', 'criteriaDefinedAt',
                     'criteria', 'sourceId', 'licence', 'dataset', 'output', 'environmentSha256', 'wallTimeMillis',
                     'review', 'claimKind'))
    if type(policy['seed']) is not int or policy['seed'] != run.seed:
        raise ValueError('Policy is for a different seed')
    if type(policy['wallTimeMillis']) is not int or not 0 <= policy['wallTimeMillis'] < 2**63:
        raise ValueError('Expected the measured duration in milliseconds')
    if policy['claimKind'] not in ('MEASUREMENT', 'SIMULATION'):
        raise ValueError('Declare measured validation scores or a simulation')
    if _timestamp(policy['criteriaDefinedAt']) > _timestamp(policy['occurredAt']):
        raise ValueError('Criteria postdate the decision')
    source = _revision(policy['dataset'], run.dataset)
    output = _revision(policy['output'], run.result)
    if source['versionId'] == output['versionId']:
        raise ValueError('Input and output must be distinct revisions')
    criteria = _criteria(policy['criteria'])
    if run.capture is not None:
        if not run.capture['criteria'] or criteria != run.capture['criteria']:
            raise ValueError('Use the criteria declared before this run. Exploratory runs cannot create decisions')
        if any(policy[k] != run.capture[k] for k in ('runId', 'environmentSha256', 'wallTimeMillis', 'criteriaDefinedAt')):
            raise ValueError('Policy differs from captured run identity, timing or environment')
        if _timestamp(policy['occurredAt']) < _timestamp(run.capture['finishedAt']):
            raise ValueError('Decision predates the captured outcome')
    cutoff = _rank({c['metric']: c['threshold'] for c in criteria}, criteria)
    ranks = {name: _rank(values, criteria) for name, values in run.metrics.items()}
    eligible = {name for name, rank in ranks.items() if all(x <= limit for x, limit in zip(rank, cutoff, strict=True))}
    winner = min(eligible, key=lambda name: (ranks[name], name), default=None)
    selected, review = _review(policy['review'], winner, ranks)
    candidates = []
    for name, scores in sorted(run.metrics.items()):
        if name == selected:
            disposition = 'SELECTED'
        elif name == winner:
            disposition = 'OVERRIDDEN'
        else:
            disposition = 'OUTRANKED' if name in eligible else 'BELOW_THRESHOLD'
        candidates.append({
            'id': name, 'technique': 'ALGORITHM' if name == 'learned_late' else 'MODEL',
            'provider': 'PictoGlyph', 'model': name, 'version': run.code_sha256,
            'parametersSha256': run.parameters[name], 'promptSha256': None,
            'metrics': dict(scores), 'disposition': disposition
        })
    return {
        'schemaVersion': 1, 'decisionId': _token(policy['decisionId']), 'actorId': _token(policy['actorId']),
        'run': {'experimentId': _token(policy['experimentId']), 'runId': _token(policy['runId']),
                'codeRevision': run.code_sha256, 'splitSha256': run.split_sha256, 'seed': run.seed,
                'environmentSha256': digest(policy['environmentSha256']), 'wallTimeMillis': policy['wallTimeMillis']},
        'occurredAt': policy['occurredAt'], 'criteriaDefinedAt': policy['criteriaDefinedAt'],
        'dataset': {'revision': source, 'sourceId': _token(policy['sourceId']), 'licence': _token(policy['licence'])},
        'transformation': 'observation-learning-validation', 'claimKind': policy['claimKind'],
        'criteria': criteria, 'candidates': candidates, 'review': review, 'output': output
    }
