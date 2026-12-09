import ast
import json
from pathlib import Path

import pytest
from ast_optimizer import InputPipeline, PythonSyntaxError
from ast_optimizer.benchmark import _values_equal, _equivalent_results, optimize_source
from ast_optimizer.common.ast_utils import try_fold
from ast_optimizer.common.patterns import match_dead_branch, match_listcomp_call
from ast_optimizer.ml_optimizer import LinearCostModel, ACEOBPreferenceModel


def test_result_comparator_keeps_types_and_tolerance():
    assert _values_equal([0.3], [0.1 + 0.2])
    assert not _values_equal([True], [1])
    assert not _values_equal({'a': 1, 'b': 2}, {'b': 2, 'a': 1})


def test_missing_result_rejected():
    assert not _equivalent_results('x = 1', 'x = 1', 'example.py')


def test_nested_unsupported_result_rejected():
    assert not _equivalent_results('result = [object()]', 'result = [object()]', 'example.py')


def test_stdout_and_tuple_semantics():
    assert not _equivalent_results('print(1)\nresult = 1', 'print(2)\nresult = 1', 'example.py')
    assert not _equivalent_results('result = (1, 2)', 'result = [1, 2]', 'example.py')


def test_numeric_equivalence():
    assert _equivalent_results('result = 0.1 + 0.2', 'result = 0.3', 'example.py')


def test_multiple_inputs_use_all_cases(monkeypatch):
    import ast_optimizer.benchmark as b
    checked = []
    def verify(before, after, filename, **options):
        checked.append(options['inputs'])
        return options['inputs'] != 2
    monkeypatch.setattr(b, '_equivalent_results', verify)
    source = 'result = inputs + (2 + 3)'
    result = optimize_source(source, test_inputs=[1, 2])
    assert result.optimized_source == source
    assert checked == [1, 2]
    assert result.decisions[0]['status'] == 'semantic_rejected'


def test_measured_policy_rejects_slowdown(monkeypatch):
    import ast_optimizer.benchmark as b
    monkeypatch.setattr(b, '_equivalent_results', lambda *args, **kwargs: True)
    monkeypatch.setattr(b, '_performance_check', lambda *args, **kwargs: (0.8, False))
    source = 'result = 1 + 2'
    result = optimize_source(source, policy='measured')
    assert result.optimized_source == source
    assert result.decisions[0]['actual_speedup'] == 0.8
    assert result.decisions[0]['status'] == 'performance_rejected'


def test_final_performance_rollback(monkeypatch):
    import ast_optimizer.benchmark as b
    checks = iter(((1.2, True), (0.9, False)))
    monkeypatch.setattr(b, '_equivalent_results', lambda *args, **kwargs: True)
    monkeypatch.setattr(b, '_performance_check', lambda *args, **kwargs: next(checks))
    source = 'result = 1 + 2'
    result = optimize_source(source, policy='measured')
    assert result.optimized_source == source
    assert result.iterations == 0
    assert result.decisions[0]['status'] == 'rolled_back'


def test_constant_folding_does_not_allocate_large_format():
    assert try_fold(ast.parse("'%1000000000s' % 'x'", mode='eval').body) is None


def test_dead_branch_import_and_match_capture_are_not_removed():
    assert not match_dead_branch(ast.parse('if False:\n    import math').body[0])
    assert not match_dead_branch(ast.parse('if False:\n    match 1:\n        case x: pass').body[0])


def test_generator_refuses_calls_and_walrus():
    assert not match_listcomp_call(ast.parse('sum([f(x) for x in xs])', mode='eval').body, set())
    assert not match_listcomp_call(ast.parse('sum([(y := x) for x in xs])', mode='eval').body, set())


def test_compile_validation_rejects_return_outside_function():
    with pytest.raises(PythonSyntaxError):
        InputPipeline().process('return 1')


def test_bundled_models_are_real_loadable_artifacts():
    models = Path(__file__).resolve().parents[1] / 'ast_optimizer' / 'trained_models'
    m = LinearCostModel.from_json(models / 'linear_cost_model.json')
    r = ACEOBPreferenceModel.from_json(models / 'measured_pairwise_ranker.json')
    assert m.weights and r.weights
    assert 0 < m.predict({})
    assert 0 < r.preference('x = 1', 'x = 2') < 1
    assert json.loads((models / 'linear_cost_model.json').read_text())['training']['sample_count'] > 0


def test_measured_policy_checks_all_workloads(monkeypatch):
    import ast_optimizer.benchmark as b

    monkeypatch.setattr(b, '_equivalent_results', lambda *args, **kwargs: True)
    seen = []

    def check(*args, **kwargs):
        seen.append(kwargs['inputs'])
        return (1.2, True) if kwargs['inputs'] == 1 else (0.9, False)

    monkeypatch.setattr(b, '_performance_check', check)
    source = 'result = inputs + (2 + 3)'
    result = optimize_source(source, policy='measured', test_inputs=[1, 2])
    assert result.optimized_source == source
    assert seen == [1, 2]
    assert result.decisions[0]['workload_speedups'] == [1.2, 0.9]


def test_benchmark_reports_all_workloads():
    from ast_optimizer.benchmark import benchmark_source

    result = benchmark_source('result = inputs', repeats=2, warmups=0, test_inputs=[1, 2])
    assert len(result.workload_results) == 2
    assert [row['baseline_result'] for row in result.workload_results] == [1, 2]
    assert all(row['equivalent'] for row in result.workload_results)
    assert all(len(row['baseline_seconds']) == 2 for row in result.workload_results)
