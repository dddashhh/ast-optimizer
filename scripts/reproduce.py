"""Measure generated programs, train two models and evaluate held-out templates."""
import argparse
import json
import math
import platform
import sys
import hashlib
import statistics
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ast_optimizer.ml_optimizer.dataset import TrainingExample, CollectionSummary
from ast_optimizer.ml_optimizer.feature_vector import candidate_feature_vector
from ast_optimizer.benchmark import _values_equal
from ast_optimizer.ml_optimizer.training import train_model, _regression_metrics
from ast_optimizer.ml_optimizer import LinearCostModel
from ast_optimizer.ml_optimizer.models import HeuristicCostModel
from ast_optimizer.ml_optimizer.aceob import train_aceob_model, evaluate_aceob_model, ACEOBPreferenceModel
from ast_optimizer.input_layer.pipeline import InputPipeline
from ast_optimizer.analyzer import ASTAnalyzer
from ast_optimizer.transformer import ASTTransformer
from ast_optimizer.codegen import CodeGenerator


EXPRESSION_SPLITS = {
    'train': (
        'x * 3 + 1', 'x % 17', 'x * x - 2', 'x + 11',
        'x * 5 - 9', 'x % 23 + 4', 'x // 5', 'x & 63',
        '(x + 3) * (x - 2)', 'x % 7 * 9', 'x >> 2', 'x * 2 + x % 13',
    ),
    'validation': (
        '(x + 4) // 3', 'x * 7 + 3', 'x % 31 - 8', '(x >> 1) + 2',
    ),
    'test': (
        'x ^ 7', '(x * x + 5) // 7', 'x & 127', '(x % 19) * (x % 11)',
    ),
}


def cases():
    expressions = [(split, expr) for split, group in EXPRESSION_SPLITS.items() for expr in group]
    for i, (split, expr) in enumerate(expressions):
        for n in (3000, 12000, 30000):
            variants = {
                'append': f'result = []\nfor x in values:\n    result.append({expr})\n',
                'filter': f'result = []\nfor x in values:\n    if x % {i+2} == 0:\n        result.append({expr})\n',
                'sum': f'result = sum([{expr} for x in values])\n',
                'max': f'result = max([{expr} for x in values])\n',
                'fold': f'result = sum(({expr}) + ({i+2} * 7) for x in values)\n',
                'branch': f'result = []\nfor x in values:\n    if False:\n        pass\n    result.append({expr})\n',
                'negation': f'result = sum(not (x in ({i+1}, 8, 19)) for x in values)\n',
            }
            for family, source in variants.items():
                yield split, f'{family}_{i}_{n}', f'values = range({n})\n' + source


def collect_generated(source, filename, repeats, warmups):
    """Only for the closed, internally generated corpus; never execute external code here."""
    tree = InputPipeline().process(source, filename=filename)
    analysis = ASTAnalyzer().analyze(tree)
    baseline = compile(source, filename, 'exec')
    def run(code):
        namespace = {}
        exec(code, namespace)
        return namespace['result']
    expected = run(baseline)
    rows = []
    rejected = failures = transforms = 0
    for candidate in analysis.candidates:
        try:
            generated = CodeGenerator().generate(ASTTransformer().transform(tree, candidate)).text
            optimized = compile(generated, filename, 'exec')
        except Exception:
            transforms += 1
            continue
        try:
            if not _values_equal(expected, run(optimized)):
                rejected += 1
                continue
            for _ in range(warmups):
                run(baseline)
                run(optimized)
            timings = [[], []]
            for i in range(repeats):
                for j in (0, 1) if i % 2 == 0 else (1, 0):
                    code = (baseline, optimized)[j]
                    start = time.perf_counter_ns()
                    result = run(code)
                    timings[j].append((time.perf_counter_ns() - start) / 1e9)
                    del result
            a, b = map(statistics.median, timings)
            rows.append(TrainingExample(1, hashlib.sha256(source.encode()).hexdigest(), filename,
                         candidate.type.value, candidate.id, candidate_feature_vector(candidate, analysis.features, len(analysis.candidates)),
                         a, b, a/b, platform.python_version(), tuple(timings[0]), tuple(timings[1])))
        except Exception:
            failures += 1
    return CollectionSummary(tuple(rows), len(analysis.candidates), transforms, rejected, failures)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def jsonl(path, rows):
    path.write_text(''.join(json.dumps(x, ensure_ascii=False, allow_nan=False)+'\n' for x in rows), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--repeats', type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error('at least three repeats required')
    data, models, reports = (ROOT / p for p in ('data', 'ast_optimizer/trained_models', 'reports'))
    for p in (data, models, reports):
        p.mkdir(parents=True, exist_ok=True)
    groups = {s: [] for s in ('train', 'validation', 'test')}
    pairs = {s: [] for s in groups}
    corpus = []
    if not args.reuse:
        for split, name, source in cases():
            summary = collect_generated(source, name+'.py', args.repeats, 2)
            corpus.append({'split': split, 'source_id': name, 'source': source, 'candidates': summary.candidates_seen,
                           'examples': len(summary.examples), 'rejected_semantics': summary.rejected_semantics,
                           'rejected_transformations': summary.rejected_transformations, 'measurement_failures': summary.measurement_failures})
            tree = InputPipeline().process(source, filename=name+'.py')
            lookup = {c.id: c for c in ASTAnalyzer().analyze(tree).candidates}
            for example in summary.examples:
                groups[split].append({**example.to_dict(), 'split': split, 'source_id': name, 'provenance': 'generated_microbenchmark'})
                transformed = CodeGenerator().generate(ASTTransformer().transform(tree, lookup[example.candidate_id])).text
                if abs(math.log(example.actual_speedup)) >= math.log(1.05):
                    slow, fast = (source, transformed) if example.actual_speedup > 1 else (transformed, source)
                    pairs[split].append({'inefficient_code': slow, 'efficient_code': fast, 'source_id': name, 'split': split,
                                         'measured_speedup': max(example.actual_speedup, 1/example.actual_speedup), 'provenance': 'generated_microbenchmark'})
            print(name, len(summary.examples), flush=True)
        jsonl(data/'corpus.jsonl', corpus)
        for split in groups:
            jsonl(data / f'{split}.jsonl', groups[split])
            jsonl(data / f'{split}_pairs.jsonl', pairs[split])
    else:
        for split in groups:
            groups[split] = [json.loads(x) for x in (data/f'{split}.jsonl').read_text().splitlines()]
            pairs[split] = [json.loads(x) for x in (data/f'{split}_pairs.jsonl').read_text().splitlines()]
    candidates = []
    model_path = models/'linear_cost_model.json'
    for ridge in (0.1, 1.0, 10.0, 100.0):
        train_model(data/'train.jsonl', model_path, ridge=ridge)
        m = LinearCostModel.from_json(model_path)
        val = groups['validation']
        metrics = _regression_metrics([r['actual_speedup'] for r in val], [m.predict(r['features']) for r in val])
        candidates.append((metrics['mae'], ridge))
    ridge = min(candidates)[1]
    train_model(data/'train.jsonl', model_path, ridge=ridge)
    linear = LinearCostModel.from_json(model_path)
    payload = json.loads(model_path.read_text())
    payload['training']['dataset'] = 'data/train.jsonl'
    write_json(model_path, payload)
    rank_path = models/'measured_pairwise_ranker.json'
    train_aceob_model(data/'train_pairs.jsonl', rank_path, epochs=100)
    payload = json.loads(rank_path.read_text())
    payload['name'] = 'measured-synthetic-pairwise-ranker'
    payload['note'] = 'Trained on measured generated microbenchmarks, NOT ACEOB.'
    write_json(rank_path, payload)
    ranker = ACEOBPreferenceModel.from_json(rank_path)
    results = {'provenance': 'generated microbenchmarks; not ACEOB', 'python': platform.python_version(),
               'platform': platform.platform(), 'repeats': len(groups['train'][0].get('baseline_seconds', [])) or None, 'warmups': 2,
               'split_strategy': 'disjoint expression templates (12/4/4), sizes shared; families shared',
               'expression_splits': EXPRESSION_SPLITS,
               'measurement': 'trusted generated code only; compiled once, alternating order, perf_counter_ns, median',
               'ridge_validation_mae': candidates, 'selected_ridge': ridge, 'splits': {}}
    mean_train = sum(r['actual_speedup'] for r in groups['train'])/len(groups['train'])
    for split, rows in groups.items():
        y = [r['actual_speedup'] for r in rows]
        results['splits'][split] = {'examples': len(rows), 'sources': len({r['source_id'] for r in rows}), 'pairs': len(pairs[split]),
                                    'linear': _regression_metrics(y, [linear.predict(r['features']) for r in rows]),
                                    'no_change_baseline': _regression_metrics(y, [1.0]*len(y)),
                                    'mean_baseline': _regression_metrics(y, [mean_train]*len(y)),
                                    'heuristic_baseline': _regression_metrics(y, [HeuristicCostModel().predict(r['features']) for r in rows]),
                                    'pairwise': evaluate_aceob_model(ranker, data/f'{split}_pairs.jsonl') if pairs[split] else None}
    write_json(reports/'training_metrics.json', results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
