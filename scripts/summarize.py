import csv
import hashlib
import json
import math
import sys
import statistics
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
TRAINING_METRICS = DATA / "training_metrics.json"
SPLITS = ("train", "validation", "test")
sys.path.insert(0, str(ROOT))

from ast_optimizer.ml_optimizer import LinearCostModel, ACEOBPreferenceModel
from ast_optimizer.ml_optimizer.aceob import evaluate_aceob_model
from ast_optimizer.ml_optimizer.training import _regression_metrics
from scripts.reproduce import EXPRESSION_SPLITS, cases


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows(rows)


def verify_measurements(metrics):
    corpus = load_jsonl(DATA / "corpus.jsonl")
    sources = {row["source_id"]: row for row in corpus}
    expected_sources = {name: (split, source) for split, name, source in cases()}
    if len(corpus) != len(sources) or set(sources) != set(expected_sources):
        raise ValueError("Invalid corpus size or duplicate source IDs")
    if len({row["source"] for row in corpus}) != len(corpus):
        raise ValueError("Duplicate source code")
    for name, row in sources.items():
        if (row["split"], row["source"]) != expected_sources[name]:
            raise ValueError(f"Corpus generator mismatch: {name}")
    if metrics["expression_splits"] != {key: list(value) for key, value in EXPRESSION_SPLITS.items()}:
        raise ValueError("Expression split mismatch")
    seen = set()
    hashes = set()
    count = 0
    for split in SPLITS:
        rows = load_jsonl(DATA / f"{split}.jsonl")
        ids = {row["source_id"] for row in rows}
        split_hashes = {row["source_hash"] for row in rows}
        expected_ids = {name for name, row in sources.items() if row["split"] == split}
        if (seen & ids or hashes & split_hashes or ids != expected_ids
                or len(rows) != len(ids) or len(split_hashes) != len(ids)
                or len(rows) != metrics["splits"][split]["examples"]
                or len(ids) != metrics["splits"][split]["sources"]):
            raise ValueError(f"Invalid split: {split}")
        seen.update(ids)
        hashes.update(split_hashes)
        for row in rows:
            source = sources[row["source_id"]]
            digest = hashlib.sha256(source["source"].encode()).hexdigest()
            a = row["baseline_seconds"]
            b = row["candidate_seconds"]
            if (
                row["source_hash"] != digest
                or row["split"] != source["split"]
                or len(a) != metrics["repeats"]
                or len(b) != metrics["repeats"]
                or min(a + b) <= 0
                or statistics.median(a) != row["baseline_median_seconds"]
                or statistics.median(b) != row["candidate_median_seconds"]
                or statistics.median(a) / statistics.median(b) != row["actual_speedup"]
            ):
                raise ValueError(f"Invalid measurement: {row['source_id']}")
            count += len(a) + len(b)
        pairs = load_jsonl(DATA / f"{split}_pairs.jsonl")
        eligible = {row["source_id"]: row for row in rows
                    if abs(math.log(row["actual_speedup"])) >= math.log(1.05)}
        if len(pairs) != len(eligible) or len(pairs) != metrics["splits"][split]["pairs"]:
            raise ValueError(f"Pair count mismatch: {split}")
        if {pair["source_id"] for pair in pairs} != set(eligible):
            raise ValueError(f"Pair provenance mismatch: {split}")
        for pair in pairs:
            source_id = pair["source_id"]
            speedup = eligible[source_id]["actual_speedup"]
            original_key = "inefficient_code" if speedup > 1 else "efficient_code"
            if (pair["split"] != split or pair[original_key] != sources[source_id]["source"]
                    or not math.isclose(pair["measured_speedup"], max(speedup, 1 / speedup))):
                raise ValueError(f"Invalid measured pair: {source_id}")
    return len(sources), count


def verify_models(metrics):
    models = ROOT / "ast_optimizer" / "trained_models"
    linear = LinearCostModel.from_json(models / "linear_cost_model.json")
    ranker = ACEOBPreferenceModel.from_json(models / "measured_pairwise_ranker.json")
    if (load_json(models / "linear_cost_model.json")["training"]["sample_count"] != metrics["splits"]["train"]["examples"]
            or load_json(models / "measured_pairwise_ranker.json")["training"]["valid_pair_count"] != metrics["splits"]["train"]["pairs"]):
        raise ValueError("Model training counts mismatch")
    for split in SPLITS:
        rows = load_jsonl(DATA / f"{split}.jsonl")
        expected = metrics["splits"][split]
        actual = _regression_metrics(
            [row["actual_speedup"] for row in rows],
            [linear.predict(row["features"]) for row in rows],
        )
        for key in actual:
            if not math.isclose(actual[key], expected["linear"][key], rel_tol=1e-10):
                raise ValueError(f"Model metrics mismatch: {split}/{key}")
        rank = evaluate_aceob_model(ranker, DATA / f"{split}_pairs.jsonl")
        if rank["correct_pair_count"] != expected["pairwise"]["correct_pair_count"]:
            raise ValueError(f"Ranker metrics mismatch: {split}")


def bar_chart(path, title, subtitle, items, unit):
    width = 900
    height = 120 + 61 * len(items)
    maximum = max(value for _, value, _ in items) * 1.15
    output = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc" rx="12"/>',
        '<g font-family="Arial, sans-serif" fill="#162536">',
        f'<text x="28" y="35" font-size="22" font-weight="700">{escape(title)}</text>',
        f'<text x="28" y="60" font-size="14" fill="#526579">{escape(subtitle)}</text>',
    ]
    for index, (label, value, color) in enumerate(items):
        y = 84 + 61 * index
        length = value / maximum * 510
        output.extend([
            f'<text x="28" y="{y + 20}" font-size="14">{escape(label)}</text>',
            f'<rect x="250" y="{y}" width="510" height="28" rx="4" fill="#e2e8f0"/>',
            f'<rect x="250" y="{y}" width="{length:.2f}" height="28" rx="4" fill="{color}"/>',
            f'<text x="{260 + length:.2f}" y="{y + 20}" font-size="14" font-weight="600">{value:.3f}{unit}</text>',
        ])
    output.extend(['</g>', '</svg>'])
    path.write_text("\n".join(output), encoding="utf-8")


def test_summary():
    path = REPORTS / "tests.xml"
    if not path.exists():
        return "XML-отчёт тестирования отсутствует; выполните pytest с --junitxml=reports/tests.xml."
    root = ElementTree.parse(path).getroot()
    suites = list(root.iter("testsuite"))
    keys = ("tests", "failures", "errors", "skipped")
    totals = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in keys}
    passed = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    summary = (
        f"Пройдено: {passed}; пропущено: {totals['skipped']}; "
        f"ошибок: {totals['errors']}; провалов: {totals['failures']}."
    )
    coverage = REPORTS / "coverage.xml"
    if coverage.exists():
        rate = float(ElementTree.parse(coverage).getroot().get("line-rate"))
        summary += f" Покрытие строк: {rate:.1%}."
    return summary


def main():
    metrics = load_json(TRAINING_METRICS)
    source_count, sample_count = verify_measurements(metrics)
    verify_models(metrics)
    REPORTS.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Результаты экспериментов — AST Optimizer 1.2.1",
        "",
        f"Среда: Python {metrics['python']}, {metrics['platform']}.",
        "",
        "## 1. Данные и методика",
        "",
        f"Корпус: {source_count} уникальных программ, 7 семейств шаблонов, 20 выражений; "
        f"{metrics['repeats']} замеров каждой версии после двух прогревов, "
        f"{sample_count} сохранённых временных наблюдений.",
        "",
        "Время измерено через perf_counter_ns в чередующемся порядке A/B и B/A. "
        "Программы компилируются до замеров. Метка speedup = median(T_before) / median(T_after). "
        "Сырые данные, медианы, хеши, разделение и метрики загруженных моделей проверены автоматически.",
        "",
        "Train/validation/test разделены по выражениям (12/4/4); 252/84/84 программы, в 4 раза больше релиза 1.1. "
        "Совпадающие исходники и пересечения между выборками исключены, но используются родственные шаблоны. "
        "Это не проверка переносимости на независимые реальные задачи. ACEOB не использован.",
        "",
        "## 2. Качество моделей",
        "",
        f"Ridge λ = {metrics['selected_ridge']:g}, выбрана по validation MAE. "
        "Pairwise Logistic Ranker обучен на парах с измеренным отличием ≥ 5%.",
        "",
        "| Выборка | Программы | Пары | MAE | RMSE | R² | Pairwise accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    model_rows = [["split", "programs", "pairs", "mae", "rmse", "r2", "pairwise_accuracy"]]
    for split in SPLITS:
        row = metrics["splits"][split]
        reg, pair = row["linear"], row["pairwise"]
        accuracy = pair["pairwise_accuracy"]
        lines.append(
            f"| {split} | {row['sources']} | {row['pairs']} | {reg['mae']:.4f} | "
            f"{reg['rmse']:.4f} | {reg['r2']:.4f} | {accuracy:.2%} "
            f"({pair['correct_pair_count']}/{pair['valid_pair_count']}) |"
        )
        model_rows.append([split, row["sources"], row["pairs"], reg["mae"], reg["rmse"], reg["r2"], accuracy])
    write_csv(REPORTS / "model_metrics.csv", model_rows)
    lines.extend(["", "### Сравнение на test", "", "| Модель | MAE | RMSE | R² |", "|---|---:|---:|---:|"])
    test = metrics["splits"]["test"]
    for label, key in (
        ("Ridge", "linear"),
        ("HeuristicCostModel", "heuristic_baseline"),
        ("Speedup = 1", "no_change_baseline"),
        ("Среднее train", "mean_baseline"),
    ):
        row = test[key]
        lines.append(f"| {label} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['r2']:.4f} |")
    bar_chart(
        REPORTS / "model_mae.svg", "Ошибка прогноза speedup", "Test MAE — меньше означает лучше",
        [("Ridge", test["linear"]["mae"], "#137b80"),
         ("Heuristic", test["heuristic_baseline"]["mae"], "#8395a7"),
         ("Speedup = 1", test["no_change_baseline"]["mae"], "#8395a7"),
         ("Среднее train", test["mean_baseline"]["mae"], "#8395a7")], "",
    )
    lines.extend(["", "![Сравнение MAE](model_mae.svg)"])
    previous = REPORTS / "audit" / "release-1.1"
    previous_linear = previous / "linear_cost_model.json"
    previous_ranker = previous / "measured_pairwise_ranker.json"
    if previous_linear.exists() and previous_ranker.exists():
        rows = load_jsonl(DATA / "test.jsonl")
        old_linear = LinearCostModel.from_json(previous_linear)
        old_ranker = ACEOBPreferenceModel.from_json(previous_ranker)
        old_reg = _regression_metrics(
            [row["actual_speedup"] for row in rows],
            [old_linear.predict(row["features"]) for row in rows],
        )
        old_pair = evaluate_aceob_model(old_ranker, DATA / "test_pairs.jsonl")
        new_reg = test["linear"]
        new_pair = test["pairwise"]
        lines.extend([
            "", "### Сравнение замороженных весов 1.1 и 1.2 на одном новом test", "",
            "Обе версии оценены на одних и тех же 84 программах и 44 измеренных парах релиза 1.2. "
            "Старые веса сохранены в `audit/release-1.1/`. Тест не использовался при обучении.", "",
            "| Версия | MAE | RMSE | R² | Pairwise accuracy |",
            "|---|---:|---:|---:|---:|",
        ])
        comparison_rows = [["version", "mae", "rmse", "r2", "pairwise_accuracy"]]
        for version, reg, pair in (("1.1", old_reg, old_pair), ("1.2", new_reg, new_pair)):
            lines.append(f"| {version} | {reg['mae']:.4f} | {reg['rmse']:.4f} | "
                         f"{reg['r2']:.4f} | {pair['pairwise_accuracy']:.2%} |")
            comparison_rows.append([version, reg["mae"], reg["rmse"], reg["r2"], pair["pairwise_accuracy"]])
        write_csv(REPORTS / "release_comparison.csv", comparison_rows)
        lines.extend(["", "Разбиение и шаблоны остаются синтетическими; сравнение не доказывает переносимость на реальные программы."])

    lines.extend(["", "## 3. Демонстрация измеряемой оптимизации", ""])
    bench = REPORTS / "feature_pipeline.json"
    if bench.exists():
        row = load_json(bench)[0]
        lines.extend([
            f"Программа: `examples/feature_pipeline.py`. Модель: `{row['model_name']}`. "
            f"Результат выбора: `{row['optimization']}`. Порог принятия: 3% на каждом входе; "
            "9 повторов и два прогрева. Замеры выполняются отдельно от обучения.",
            "",
            "| Вход | Медиана до, мс | Медиана после, мс | Speedup | Результат |",
            "|---|---:|---:|---:|---|",
        ])
        timing_rows = [["input", "median_before_ms", "median_after_ms", "speedup", "equivalent"]]
        for result in row["workload_results"]:
            a = statistics.median(result["baseline_seconds"]) * 1000
            b = statistics.median(result["optimized_seconds"]) * 1000
            speedup = result["median_speedup"]
            equivalent = result["equivalent"]
            label = str(result.get("inputs", "default"))
            lines.append(f"| {label} | {a:.3f} | {b:.3f} | {speedup:.3f}× | {'совпадает' if equivalent else 'не совпадает'} |")
            timing_rows.append([label, a, b, speedup, equivalent])
        write_csv(REPORTS / "benchmark_metrics.csv", timing_rows)
        items = []
        for label, a, b, _, _ in timing_rows[1:]:
            items.extend([(f"{label} / до", a, "#8395a7"), (f"{label} / после", b, "#137b80")])
        bar_chart(REPORTS / "benchmark_time.svg", "Время выполнения", "Медианы 9 замеров, мс", items, " мс")
        if row["optimized_source"] != (ROOT / "examples" / "optimized.py").read_text(encoding="utf-8"):
            raise ValueError("Benchmark source does not match the output file")
        lines.extend(["", "![Время выполнения](benchmark_time.svg)"])
        peak_a = statistics.mean(row["baseline_memory_peak_bytes"]) / 1024
        peak_b = statistics.mean(row["optimized_memory_peak_bytes"]) / 1024
        lines.extend([
            "",
            f"Для первого входа: средний пик tracemalloc {peak_a:.2f} → {peak_b:.2f} KiB; "
            f"вызовы cProfile {row['baseline_total_calls']} → {row['optimized_total_calls']}. "
            "Профилирование проводится отдельно от замеров времени; это не полный RSS.",
            "",
            "Временные ряды, результаты по входам, решения модели и исход оптимизации — в `feature_pipeline.json`.",
        ])
    else:
        lines.append("Демонстрационные замеры отсутствуют; для их создания выполните команду benchmark из раздела воспроизведения.")
    lines.extend([
        "", "## 4. Тестирование", "", "Сохранённый локальный прогон релиза 1.2:", "", test_summary(), "",
        "Локальные результаты зависят от наличия Hypothesis. В присланном логе CI релиза 1.2 "
        "все тесты test_ast.py прошли; повторный CI для 1.2.1 и Docker не подтверждены. "
        "Проверки исправления см. в `audit/ci-hotfix.md`.",
        "", "## 5. Ограничения", "",
        "- Модели обучены на собственном синтетическом корпусе, не на оригинальном ACEOB.",
        "- Проверка конечного набора входов не доказывает общую семантическую эквивалентность.",
        "- Измерения зависят от Python, оборудования и нагрузки; ускорение не гарантируется на других данных.",
        "- Дочерний процесс не является безопасной песочницей для недоверенного кода.",
        "", "## 6. Воспроизведение", "", "```bash",
        "python scripts/reproduce.py --repeats 15",
        "python -m ast_optimizer examples/feature_pipeline.py --test-inputs examples/performance_inputs.json --repeats 9 --warmups 2 --output examples/optimized.py --report reports/feature_pipeline.json",
        "python -m pytest -ra --cov=ast_optimizer --cov-report=xml:reports/coverage.xml --junitxml=reports/tests.xml",
        "python scripts/summarize.py", "```", "",
    ])
    (REPORTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Verified {source_count} sources and {sample_count} timing observations")


if __name__ == "__main__":
    main()
