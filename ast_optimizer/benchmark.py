from __future__ import annotations

import argparse
import math
from dataclasses import asdict, replace
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ast_optimizer import InputPipeline, InvalidSourceError
from ast_optimizer.analyzer import ASTAnalyzer
from ast_optimizer.codegen import CodeGenerationError, CodeGenerator
from ast_optimizer.transformer import ASTTransformer, TransformError


@dataclass(frozen=True)
class PipelineResult:
    filename: str
    original_source: str
    optimized_source: str
    optimization: str
    candidate_count: int
    features: dict[str, float]
    applied_optimizations: tuple[str, ...] = ()
    iterations: int = 0
    termination_reason: str = "no_candidates"
    candidates_tried: int = 0
    model_name: str = ""
    decisions: tuple[dict, ...] = ()


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    baseline_seconds: tuple[float, ...]
    optimized_seconds: tuple[float, ...]
    baseline_result: object
    optimized_result: object
    optimization: str
    baseline_memory_peak_bytes: tuple[int, ...]
    optimized_memory_peak_bytes: tuple[int, ...]
    baseline_current_memory_bytes: tuple[int, ...]
    optimized_current_memory_bytes: tuple[int, ...]
    baseline_total_calls: int
    optimized_total_calls: int
    baseline_primitive_calls: int
    optimized_primitive_calls: int
    baseline_profile_seconds: float
    optimized_profile_seconds: float
    baseline_hotspots: tuple[tuple[str, int, int, float, float], ...]
    optimized_hotspots: tuple[tuple[str, int, int, float, float], ...]
    candidate_count: int
    applied_optimizations: tuple[str, ...]
    iterations: int
    termination_reason: str
    candidates_tried: int
    optimized_source: str = ""
    model_name: str = ""
    decisions: tuple[dict, ...] = ()
    workload_results: tuple[dict, ...] = ()

    @property
    def baseline_mean(self) -> float:
        return statistics.mean(self.baseline_seconds)

    @property
    def optimized_mean(self) -> float:
        return statistics.mean(self.optimized_seconds)

    @property
    def baseline_median(self) -> float:
        return statistics.median(self.baseline_seconds)

    @property
    def optimized_median(self) -> float:
        return statistics.median(self.optimized_seconds)

    @property
    def baseline_stdev(self) -> float:
        return statistics.stdev(self.baseline_seconds) if len(self.baseline_seconds) > 1 else 0.0

    @property
    def optimized_stdev(self) -> float:
        return statistics.stdev(self.optimized_seconds) if len(self.optimized_seconds) > 1 else 0.0

    @property
    def baseline_memory_peak_mean(self) -> float:
        return statistics.mean(self.baseline_memory_peak_bytes)

    @property
    def optimized_memory_peak_mean(self) -> float:
        return statistics.mean(self.optimized_memory_peak_bytes)

    @property
    def baseline_current_memory_mean(self) -> float:
        return statistics.mean(self.baseline_current_memory_bytes)

    @property
    def optimized_current_memory_mean(self) -> float:
        return statistics.mean(self.optimized_current_memory_bytes)

    @property
    def memory_reduction_percent(self) -> float:
        if self.baseline_memory_peak_mean == 0:
            return 0.0
        return (self.baseline_memory_peak_mean - self.optimized_memory_peak_mean) / self.baseline_memory_peak_mean * 100

    @property
    def speedup(self) -> float:
        if self.optimized_mean == 0:
            return 0.0
        return self.baseline_mean / self.optimized_mean


EXECUTION_TIMEOUT_SECONDS = 3.0
MAX_SOURCE_BYTES = 1_000_000
MAX_REPEATS = 100
MAX_WARMUPS = 100
MAX_ITERATIONS = 500

_CHILD_RUNNER = r'''import cProfile, contextlib, io, json, math, pstats, sys, time, tracemalloc
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8_000_000, 8_000_000))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
except (ImportError, OSError, ValueError):
    pass
__file__ = "<ast_optimizer_child>"
payload = json.loads(sys.stdin.read())
source = payload["source"]
filename = payload.get("filename", "<benchmark>")
mode = payload.get("mode", "run")
def safe_value(value):
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite result")
        return value
    if type(value) is list:
        return [safe_value(item) for item in value]
    if type(value) is tuple:
        return {"__astopt_tuple__": [safe_value(item) for item in value]}
    if type(value) is dict and all(type(k) is str for k in value):
        if any(k.startswith("__astopt_") for k in value):
            raise ValueError("reserved result key")
        return {k: safe_value(v) for k, v in value.items()}
    raise TypeError("unsupported result type: " + type(value).__name__)
class LimitedOutput(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > 65536:
            raise ValueError("output limit exceeded")
        return super().write(text)
def execute():
    namespace = {"__builtins__": __builtins__, "__file__": filename, "__name__": "__main__"}
    if "inputs" in payload:
        namespace["inputs"] = json.loads(json.dumps(payload["inputs"]))
    output, errors = LimitedOutput(), LimitedOutput()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
        exec(code, namespace, namespace)
    if "result" not in namespace:
        raise ValueError("program must define result")
    return namespace["result"], output.getvalue(), errors.getvalue()
try:
    code = compile(source, filename, "exec")
    if mode == "run":
        value, stdout, stderr = execute()
        result = {"ok": True, "value": safe_value(value), "stdout": stdout, "stderr": stderr}
    elif mode == "timing":
        for _ in range(payload["warmups"]): execute()
        durations = []
        value = None
        for _ in range(payload["repeats"]):
            start = time.perf_counter(); value, stdout, stderr = execute(); durations.append(time.perf_counter() - start)
        result = {"ok": True, "durations": durations, "value": safe_value(value), "stdout": stdout, "stderr": stderr}
    elif mode == "memory":
        peaks, currents = [], []
        for _ in range(payload["repeats"]):
            tracemalloc.start()
            try:
                execute(); current, peak = tracemalloc.get_traced_memory()
                currents.append(current); peaks.append(peak)
            finally:
                tracemalloc.stop()
        result = {"ok": True, "peaks": peaks, "currents": currents}
    elif mode == "profile":
        profiler = cProfile.Profile(); profiler.enable(); execute(); profiler.disable()
        stats = pstats.Stats(profiler)
        hotspots = sorted(
            ((f"{__import__('pathlib').Path(path).name}:{line}({func})", values[1], values[0], values[2], values[3])
             for (path, line, func), values in stats.stats.items()
             if path != __file__ and "disable" not in func and "Profiler" not in func),
            key=lambda item: (item[4], item[1]), reverse=True,
        )[:payload.get("limit", 8)]
        result = {"ok": True, "total_calls": stats.total_calls, "primitive_calls": stats.prim_calls,
                  "profile_seconds": stats.total_tt, "hotspots": hotspots}
    else:
        raise ValueError("unsupported mode")
except BaseException as exc:
    result = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:500]}
print("ASTOPT_RESULT:" + json.dumps(result, allow_nan=False))
'''


def _isolated_run(source: str, filename: str = "<benchmark>", *, mode: str = "run", **options):
    if not isinstance(source, str):
        raise TypeError("source должен быть строкой")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"Исходный код превышает лимит {MAX_SOURCE_BYTES} байт")
    payload = {"source": source, "filename": filename, "mode": mode, **options}
    with tempfile.TemporaryDirectory(prefix="ast-optimizer-") as workdir:
        command = [sys.executable, "-I", "-c", _CHILD_RUNNER]
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=workdir,
            env={"PATH": os.defpath, "PYTHONIOENCODING": "utf-8"},
            start_new_session=(os.name == "posix"),
        )
        try:
            stdout, stderr = process.communicate(json.dumps(payload), timeout=EXECUTION_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.communicate()
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            raise TimeoutError(f"Выполнение превысило лимит {EXECUTION_TIMEOUT_SECONDS:g} с") from exc
        finally:
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
        marker = "ASTOPT_RESULT:"
        lines = [line[len(marker):] for line in stdout.splitlines() if line.startswith(marker)]
        if process.returncode != 0 or not lines:
            detail = stderr[-500:] or "дочерний процесс завершился без результата"
            raise RuntimeError(f"Изолированный запуск завершился с ошибкой: {detail}")
        try:
            result = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise RuntimeError("Не удалось прочитать результат дочернего процесса") from exc
        if not result.get("ok"):
            return result
        return result


def _execute_for_verification(source: str, filename: str) -> tuple[bool, object]:
    try:
        result = _isolated_run(source, filename)
        if not result.get("ok"):
            return False, (result.get("error_type", "ExecutionError"), result.get("error", "ошибка"))
        value = result.get("value")
        if isinstance(value, dict) and "__unsupported_type__" in value:
            return False, None
        return True, value
    except (TimeoutError, RuntimeError, ValueError) as exc:
        return False, (type(exc).__name__, str(exc))

def _values_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(_values_equal(a[k], b[k]) for k in a)
    return a == b


def _equivalent_results(original_source: str, candidate_source: str, filename: str, **options) -> bool:
    try:
        a, b = (_isolated_run(code, filename, **options) for code in (original_source, candidate_source))
        return (a.get("ok") and b.get("ok") and _values_equal(a["value"], b["value"])
                and a["stdout"] == b["stdout"] and a["stderr"] == b["stderr"])
    except (TimeoutError, RuntimeError, ValueError):
        return False


def _performance_check(before, after, filename, repeats=7, warmups=2, min_gain=0.03, **options):
    a, _ = _measure(before, repeats, warmups, filename, **options)
    b, _ = _measure(after, repeats, warmups, filename, **options)
    c, _ = _measure(after, repeats, warmups, filename, **options)
    d, _ = _measure(before, repeats, warmups, filename, **options)
    ratios = [statistics.median(a) / statistics.median(b), statistics.median(d) / statistics.median(c)]
    return statistics.median(a + d) / statistics.median(b + c), min(ratios) >= 1 + min_gain


def _workloads(test_inputs):
    if test_inputs is None:
        return [{}]
    if not isinstance(test_inputs, list) or not 1 <= len(test_inputs) <= 100:
        raise ValueError("test_inputs: нужен JSON-массив из 1..100 входов")
    if len(json.dumps(test_inputs, allow_nan=False).encode()) > MAX_SOURCE_BYTES:
        raise ValueError("Слишком большой объём тестовых данных")
    return [{"inputs": value} for value in test_inputs]


def optimize_source(
    source: str, filename: str = "<input>", max_iterations: int = 100,
    model_path: str | Path | None = None, *, policy: str = "semantic",
    repeats: int = 7, warmups: int = 2, min_gain: float = 0.03, test_inputs: list | None = None,
) -> PipelineResult:
    from ast_optimizer.ml_optimizer import MLOptimizer, LinearCostModel, ACEOBPreferenceModel
    _validate_run_options(repeats, warmups, max_iterations)
    if policy not in ("semantic", "measured") or not 0 <= min_gain < 1:
        raise ValueError("Некорректная политика или порог ускорения")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"Исходный код превышает лимит {MAX_SOURCE_BYTES} байт")
    pipeline, analyzer, transformer, generator = InputPipeline(), ASTAnalyzer(), ASTTransformer(), CodeGenerator()
    default_model = Path(__file__).parent / "trained_models" / "linear_cost_model.json"
    path = Path(model_path) if model_path is not None and str(model_path) != "heuristic" else None
    if model_path is None and default_model.exists():
        path = default_model
    ranker = None
    optimizer = MLOptimizer()
    if path is not None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_type") == "aceob_pairwise_ast_ranker":
            ranker = ACEOBPreferenceModel.from_json(path)
        else:
            optimizer = MLOptimizer(LinearCostModel.from_json(path))
    workloads = _workloads(test_inputs)
    model_name = ranker.name if ranker else optimizer.model.name
    current_tree = pipeline.process(source, filename=filename)
    current_source = source
    initial = analyzer.analyze(current_tree)
    applied, decisions = [], []
    tried = 0
    termination = "max_iterations"
    seen = {source}
    while len(applied) < max_iterations:
        analysis = analyzer.analyze(current_tree)
        if not analysis.candidates:
            termination = "no_candidates"
            break
        prepared = []
        for score in optimizer.rank(analysis.candidates, analysis.features):
            candidate = score.candidate
            decision = {"candidate_id": candidate.id, "type": candidate.type.value,
                        "line": candidate.lineno, "column": candidate.col_offset,
                        "predicted_speedup": score.predicted_speedup if ranker is None else None,
                        "preference": None, "actual_speedup": None, "status": "pending"}
            try:
                generated = generator.generate(transformer.transform(current_tree, candidate)).text
                if generated in seen:
                    decision["status"] = "duplicate"
                    decisions.append(decision)
                    continue
                if ranker:
                    decision["preference"] = ranker.preference(current_source, generated)
                prepared.append((decision, generated))
            except (CodeGenerationError, TransformError, ValueError, RuntimeError, TypeError):
                decision["status"] = "transform_error"
                decisions.append(decision)
        prepared.sort(key=lambda item: -(item[0]["preference"] if ranker else item[0]["predicted_speedup"]))
        accepted = False
        for decision, _ in prepared:
            decision["status"] = "not_tried"
            decisions.append(decision)
        for decision, generated in prepared:
            tried += 1
            if not all(_equivalent_results(source, generated, filename, **workload) for workload in workloads):
                decision["status"] = "semantic_rejected"
                continue
            if policy == "measured":
                try:
                    checks = [_performance_check(current_source, generated, filename, repeats, warmups, min_gain, **workload) for workload in workloads]
                    decision["actual_speedup"] = checks[0][0]
                    decision["workload_speedups"] = [speedup for speedup, _ in checks]
                    improves = all(passed for _, passed in checks)
                except (RuntimeError, TimeoutError, ValueError, ZeroDivisionError):
                    decision["status"] = "measurement_error"
                    continue
                if not improves:
                    decision["status"] = "performance_rejected"
                    continue
            current_tree = pipeline.process(generated, filename=filename)
            current_source = generated
            seen.add(generated)
            applied.append(decision["type"])
            decision["status"] = "accepted"
            accepted = True
            break
        if not accepted:
            termination = "no_verified_candidate"
            break
    if policy == "measured" and applied:
        try:
            improves = all(_performance_check(source, current_source, filename, repeats, warmups, min_gain, **workload)[1] for workload in workloads)
        except (RuntimeError, TimeoutError, ValueError, ZeroDivisionError):
            improves = False
        if not improves:
            for decision in decisions:
                if decision["status"] == "accepted":
                    decision["status"] = "rolled_back"
            current_source, applied, termination = source, [], "final_performance_rejected"
    if termination == "max_iterations" and not analyzer.analyze(current_tree).candidates:
        termination = "no_candidates"
    return PipelineResult(filename, source, current_source, ", ".join(applied) if applied else "не применена",
                          len(initial.candidates), initial.features.to_vector(), tuple(applied), len(applied),
                          termination, tried, model_name, tuple(decisions))


def generate_synthetic_cases(seed: int = 0, size: int = 5000) -> list[tuple[str, str]]:
    if size < 1:
        raise ValueError("size должен быть положительным")
    rng = random.Random(seed)
    values = [rng.randint(1, 100) for _ in range(size)]
    values_literal = repr(values)
    return [
        ("constant_folding", f"values = {values_literal}\nresult = sum(x * (2 + 3) for x in values)\n"),
        ("loop_to_comprehension", f"values = {values_literal}\nresult = []\nfor x in values:\n    if x % 2 == 0:\n        result.append(x * 2)\nresult = sum(result)\n"),
        ("listcomp_to_generator", f"values = {values_literal}\nresult = sum([x * x for x in values])\n"),
    ]


def _measure(source: str, repeats: int, warmups: int, filename: str = "<benchmark>", **options) -> tuple[tuple[float, ...], object]:
    _validate_run_options(repeats, warmups, 100)
    result = _isolated_run(source, filename, mode="timing", repeats=repeats, warmups=warmups, **options)
    if not result.get("ok"):
        raise RuntimeError(f"Ошибка выполнения программы: {result.get('error_type')}: {result.get('error')}")
    return tuple(result["durations"]), result.get("value")


def _measure_memory(source: str, repeats: int, filename: str, **options) -> tuple[tuple[int, ...], tuple[int, ...]]:
    _validate_run_options(repeats, 0, 100)
    result = _isolated_run(source, filename, mode="memory", repeats=repeats, **options)
    if not result.get("ok"):
        raise RuntimeError(f"Ошибка измерения памяти: {result.get('error_type')}: {result.get('error')}")
    return tuple(result["peaks"]), tuple(result["currents"])


def _profile_calls(source: str, filename: str, limit: int = 8, **options) -> tuple[int, int, float, tuple[tuple[str, int, int, float, float], ...]]:
    result = _isolated_run(source, filename, mode="profile", limit=limit, **options)
    if not result.get("ok"):
        raise RuntimeError(f"Ошибка профилирования: {result.get('error_type')}: {result.get('error')}")
    return (result["total_calls"], result["primitive_calls"], result["profile_seconds"],
            tuple(tuple(item) for item in result["hotspots"]))


def _validate_run_options(repeats: int, warmups: int, max_iterations: int) -> None:
    if not 1 <= repeats <= MAX_REPEATS:
        raise ValueError(f"repeats должен быть в диапазоне 1..{MAX_REPEATS}")
    if not 0 <= warmups <= MAX_WARMUPS:
        raise ValueError(f"warmups должен быть в диапазоне 0..{MAX_WARMUPS}")
    if not 1 <= max_iterations <= MAX_ITERATIONS:
        raise ValueError(f"max_iterations должен быть в диапазоне 1..{MAX_ITERATIONS}")

def benchmark_source(
    source: str,
    filename: str = "<input>",
    repeats: int = 7,
    warmups: int = 2,
    max_iterations: int = 100,
    model_path: str | Path | None = None, *, policy: str = "measured", min_gain: float = 0.03, test_inputs: list | None = None,
) -> BenchmarkResult:
    _validate_run_options(repeats, warmups, max_iterations)
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"Исходный код превышает лимит {MAX_SOURCE_BYTES} байт")
    pipeline_result = optimize_source(source, filename, max_iterations=max_iterations, model_path=model_path, policy=policy, repeats=repeats, warmups=warmups, min_gain=min_gain, test_inputs=test_inputs)
    workloads = _workloads(test_inputs)
    workload = workloads[0]
    baseline_times, baseline_value = _measure(source, repeats, warmups, filename, **workload)
    optimized_source = pipeline_result.optimized_source
    optimized_times, optimized_value = _measure(optimized_source, repeats, warmups, filename, **workload)
    optimization = pipeline_result.optimization
    if not _values_equal(baseline_value, optimized_value) or not all(_equivalent_results(source, optimized_source, filename, **item) for item in workloads):
        optimized_source = source
        optimized_times, optimized_value = _measure(source, repeats, warmups, filename, **workload)
        optimization = "отклонена: результат отличается"
        pipeline_result = replace(
            pipeline_result,
            applied_optimizations=(),
            iterations=0,
            termination_reason="final_semantic_rejected",
            decisions=tuple(
                {**decision, "status": "rolled_back"}
                if decision["status"] == "accepted" else decision
                for decision in pipeline_result.decisions
            ),
        )
    baseline_memory_peak, baseline_memory_current = _measure_memory(source, repeats, filename, **workload)
    optimized_memory_peak, optimized_memory_current = _measure_memory(optimized_source, repeats, filename, **workload)
    baseline_calls, baseline_primitive, baseline_profile_time, baseline_hotspots = _profile_calls(source, filename, **workload)
    optimized_calls, optimized_primitive, optimized_profile_time, optimized_hotspots = _profile_calls(optimized_source, filename, **workload)
    workload_results = []
    for index, item in enumerate(workloads):
        if index == 0:
            a, b = baseline_times, optimized_times
            av, bv = baseline_value, optimized_value
        else:
            a, av = _measure(source, repeats, warmups, filename, **item)
            b, bv = _measure(optimized_source, repeats, warmups, filename, **item)
        workload_results.append({
            "index": index,
            **item,
            "baseline_seconds": a,
            "optimized_seconds": b,
            "baseline_result": av,
            "optimized_result": bv,
            "equivalent": _equivalent_results(source, optimized_source, filename, **item),
            "median_speedup": statistics.median(a) / statistics.median(b),
        })
    return BenchmarkResult(
        name=Path(filename).name if filename != "<input>" else "input.py",
        baseline_seconds=baseline_times,
        optimized_seconds=optimized_times,
        baseline_result=baseline_value,
        optimized_result=optimized_value,
        optimization=optimization,
        baseline_memory_peak_bytes=baseline_memory_peak,
        optimized_memory_peak_bytes=optimized_memory_peak,
        baseline_current_memory_bytes=baseline_memory_current,
        optimized_current_memory_bytes=optimized_memory_current,
        baseline_total_calls=baseline_calls,
        optimized_total_calls=optimized_calls,
        baseline_primitive_calls=baseline_primitive,
        optimized_primitive_calls=optimized_primitive,
        baseline_profile_seconds=baseline_profile_time,
        optimized_profile_seconds=optimized_profile_time,
        baseline_hotspots=baseline_hotspots,
        optimized_hotspots=optimized_hotspots,
        candidate_count=pipeline_result.candidate_count,
        applied_optimizations=pipeline_result.applied_optimizations,
        iterations=pipeline_result.iterations,
        termination_reason=pipeline_result.termination_reason,
        candidates_tried=pipeline_result.candidates_tried,
        optimized_source=optimized_source, model_name=pipeline_result.model_name, decisions=pipeline_result.decisions,
        workload_results=tuple(workload_results),
    )


def benchmark_file(
    path: str | Path, repeats: int = 7, warmups: int = 2, max_iterations: int = 100,
    model_path: str | Path | None = None, *, policy: str = "measured", min_gain: float = 0.03, test_inputs: list | None = None,
) -> BenchmarkResult:
    file_path = Path(path)
    if file_path.suffix != ".py":
        raise ValueError("Входной файл должен иметь расширение .py")
    _validate_run_options(repeats, warmups, max_iterations)
    if not file_path.is_file():
        raise ValueError("Входной путь должен указывать на существующий обычный файл")
    if file_path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError(f"Входной файл превышает лимит {MAX_SOURCE_BYTES} байт")
    source = file_path.read_text(encoding="utf-8")
    return benchmark_source(source, str(file_path), repeats, warmups, max_iterations, model_path=model_path, policy=policy, min_gain=min_gain, test_inputs=test_inputs)


def run_benchmarks(
    seed: int = 0,
    size: int = 5000,
    repeats: int = 7,
    warmups: int = 2,
    max_iterations: int = 100,
    model_path: str | Path | None = None, *, policy: str = "measured", min_gain: float = 0.03,
) -> list[BenchmarkResult]:
    _validate_run_options(repeats, warmups, max_iterations)
    if not 1 <= size <= 100_000:
        raise ValueError("size должен быть в диапазоне 1..100000")
    return [
        benchmark_source(source, f"{name}.py", repeats, warmups, max_iterations, model_path=model_path, policy=policy, min_gain=min_gain)
        for name, source in generate_synthetic_cases(seed=seed, size=size)
    ]


def print_report(results: list[BenchmarkResult]) -> None:
    print("\nРЕЗУЛЬТАТЫ AST-ОПТИМИЗАТОРА")
    print("=" * 100)
    print(f"{'Тест':<25} {'Оптимизация':<30} {'Исходный, мс':>13} {'Новый, мс':>12} {'Ускорение':>10}")
    print("-" * 100)
    for result in results:
        print(f"{result.name:<25} {result.optimization[:30]:<30} {result.baseline_mean * 1000:>13.3f} "
              f"{result.optimized_mean * 1000:>12.3f} {result.speedup:>9.3f}x")
        print(f"  модель: {result.model_name}")
        print(f"  кандидатов найдено: {result.candidate_count}; проверено: {result.candidates_tried}; "
              f"итераций: {result.iterations}; остановка: {result.termination_reason}")
        print(f"  медиана: {result.baseline_median * 1000:.3f} / {result.optimized_median * 1000:.3f} мс; "
              f"σ: {result.baseline_stdev * 1000:.3f} / {result.optimized_stdev * 1000:.3f} мс")
        print(f"  пиковая память Python, среднее: {result.baseline_memory_peak_mean / 1024:.2f} / "
              f"{result.optimized_memory_peak_mean / 1024:.2f} KiB; изменение: {result.memory_reduction_percent:+.2f}%")
        print(f"  память после выполнения, среднее: {result.baseline_current_memory_mean / 1024:.2f} / "
              f"{result.optimized_current_memory_mean / 1024:.2f} KiB")
        print(f"  вызовы функций (cProfile): {result.baseline_total_calls} / {result.optimized_total_calls}; "
              f"примитивные: {result.baseline_primitive_calls} / {result.optimized_primitive_calls}")
        print(f"  время профилируемого запуска: {result.baseline_profile_seconds * 1000:.3f} / "
              f"{result.optimized_profile_seconds * 1000:.3f} мс (не использовать для сравнения скорости)")
        print("  горячие функции исходного кода:")
        for function, calls, primitive, internal, cumulative in result.baseline_hotspots[:5]:
            print(f"    {function}: вызовы={calls}, примитивные={primitive}, собственное={internal * 1000:.3f} мс, "
                  f"накопленное={cumulative * 1000:.3f} мс")
        print("  горячие функции оптимизированного кода:")
        for function, calls, primitive, internal, cumulative in result.optimized_hotspots[:5]:
            print(f"    {function}: вызовы={calls}, примитивные={primitive}, собственное={internal * 1000:.3f} мс, "
                  f"накопленное={cumulative * 1000:.3f} мс")
    if results:
        baseline = statistics.mean(item.baseline_mean for item in results)
        optimized = statistics.mean(item.optimized_mean for item in results)
        speedup = baseline / optimized if optimized else 0.0
        print("-" * 100)
        print(f"Среднее по тестам: исходный {baseline * 1000:.3f} мс; новый {optimized * 1000:.3f} мс; ускорение {speedup:.3f}x")
        print(f"Smoke check результата: {'пройдена' if all(_values_equal(x.baseline_result, x.optimized_result) for x in results) else 'ошибка'}")
        print(f"Измерений на версию: {len(results[0].baseline_seconds)}; прогревочных запусков: задаются параметром --warmups")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Полный цикл AST-оптимизации и сравнения производительности",
        epilog=("Внимание: код запускается в отдельном процессе с тайм-аутом, "
                "но это не полноценная песочница. Недоверенный код всё ещё может "
                "обращаться к файлам и сети с правами текущего пользователя."),
    )
    parser.add_argument("input", nargs="?", help="Путь к Python-файлу для анализа и benchmark")
    parser.add_argument("--size", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Куда сохранить сгенерированный оптимизированный код")
    parser.add_argument("--model", help="JSON cost-модель или pairwise ranker; heuristic для baseline")
    parser.add_argument("--policy", choices=("semantic", "measured"), default="measured")
    parser.add_argument("--min-gain", type=float, default=0.03)
    parser.add_argument("--test-inputs", help="JSON-файл: массив входов; код получает переменную inputs. Все входы проверяются и измеряются")
    parser.add_argument("--report", help="JSON-отчёт о benchmark и решениях")
    args = parser.parse_args()
    try:
        _validate_run_options(args.repeats, args.warmups, args.max_iterations)
        if not 1 <= args.size <= 100_000:
            raise ValueError("size должен быть в диапазоне 1..100000")
        if args.input:
            file_path = Path(args.input)
            if file_path.suffix != ".py" or not file_path.is_file():
                raise ValueError("input должен быть существующим файлом с расширением .py")
            if file_path.stat().st_size > MAX_SOURCE_BYTES:
                raise ValueError(f"Входной файл превышает лимит {MAX_SOURCE_BYTES} байт")
            if args.output and Path(args.output).resolve() == file_path.resolve():
                raise ValueError("Файл вывода не должен совпадать с исходным файлом")
            source = file_path.read_text(encoding="utf-8")
            result = benchmark_source(source, str(file_path), args.repeats, args.warmups, args.max_iterations,
                                      model_path=args.model, policy=args.policy, min_gain=args.min_gain,
                                      test_inputs=json.loads(Path(args.test_inputs).read_text(encoding="utf-8")) if args.test_inputs else None)
            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(result.optimized_source, encoding="utf-8")
            results = [result]
        else:
            if args.test_inputs or args.output:
                raise ValueError("--test-inputs и --output требуют входного Python-файла")
            results = run_benchmarks(seed=args.seed, size=args.size, repeats=args.repeats,
                                     warmups=args.warmups, max_iterations=args.max_iterations,
                                     model_path=args.model, policy=args.policy, min_gain=args.min_gain)
        print_report(results)
        if args.report:
            path = Path(args.report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([{**asdict(r), "speedup": r.speedup,
                                        "median_speedup": r.baseline_median / r.optimized_median}
                                        for r in results], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, UnicodeError, ValueError, RuntimeError, TimeoutError, InvalidSourceError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
