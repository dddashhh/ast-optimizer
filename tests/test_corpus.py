from collections import Counter

from scripts.reproduce import EXPRESSION_SPLITS, cases
from scripts.summarize import REPORTS, load_json, verify_measurements, verify_models


def test_expanded_corpus_generator():
    expressions = [expr for group in EXPRESSION_SPLITS.values() for expr in group]
    programs = list(cases())
    assert len(expressions) == len(set(expressions)) == 20
    assert Counter(split for split, _, _ in programs) == {
        'train': 252, 'validation': 84, 'test': 84,
    }
    assert len({name for _, name, _ in programs}) == 420
    assert len({source for _, _, source in programs}) == 420


def test_expanded_release_artifacts():
    metrics = load_json(REPORTS / 'training_metrics.json')
    assert metrics['repeats'] == 15
    assert verify_measurements(metrics) == (420, 12600)
    verify_models(metrics)
