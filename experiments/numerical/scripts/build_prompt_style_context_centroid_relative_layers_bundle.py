#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


MODELS = (
    "llama_3_2_1b",
    "llama_3_2_3b",
    "llama_3_8b",
    "olmo_3_7b_base",
    "olmo_2_13b",
    "gpt_oss_20b",
)
CONDITIONS = ("single_context", "context_centroid")
EXPECTED_METRIC_ROWS_PER_MODEL = 2 * 11 * 5 * 3 * 5
EXPECTED_MEAN_CELLS_PER_MODEL = 2 * 3 * 5 * 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate and validate the six-model context-centroid transfer sweep.")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_complete_run(root: Path, model: str) -> Path:
    matches = [path for path in root.glob(f"{model}__*") if (path / "DONE").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one complete run for {model}, found {len(matches)}.")
    return matches[0]


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_parts: list[pd.DataFrame] = []
    mean_parts: list[pd.DataFrame] = []
    coverage_parts: list[pd.DataFrame] = []
    runs: list[dict[str, object]] = []
    for model in MODELS:
        run_dir = find_complete_run(input_root, model)
        metrics_path = run_dir / "selected_transfer_summary.csv"
        means_path = run_dir / "mean_over_relative_layers_cells.csv"
        metrics = pd.read_csv(metrics_path)
        means = pd.read_csv(means_path)
        if len(metrics) != EXPECTED_METRIC_ROWS_PER_MODEL:
            raise ValueError(f"{model}: expected {EXPECTED_METRIC_ROWS_PER_MODEL} metrics, found {len(metrics)}.")
        if len(means) != EXPECTED_MEAN_CELLS_PER_MODEL:
            raise ValueError(f"{model}: expected {EXPECTED_MEAN_CELLS_PER_MODEL} mean cells, found {len(means)}.")
        if set(metrics["condition"]) != set(CONDITIONS) or metrics["relative_layer"].nunique() != 11:
            raise ValueError(f"{model}: incomplete condition or relative-layer coverage.")
        metrics_parts.append(metrics)
        mean_parts.append(means)
        for path in sorted((run_dir / "context_coverage").glob("*/*.csv")):
            local = pd.read_csv(path)
            local.insert(0, "model_alias", model)
            coverage_parts.append(local)
        run_payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        runs.append(
            {
                "model_alias": model,
                "run_id": run_dir.name,
                "model_revision": str(metrics["model_revision"].iloc[0]),
                "run_config_sha256": run_payload["run_payload"]["config_sha256"],
                "metrics_sha256": sha256(metrics_path),
                "mean_cells_sha256": sha256(means_path),
            }
        )

    metrics = pd.concat(metrics_parts, ignore_index=True)
    means = pd.concat(mean_parts, ignore_index=True)
    coverage = pd.concat(coverage_parts, ignore_index=True)
    keys = ["model_alias", "architecture", "train_family", "test_family"]
    paired = means.pivot(index=keys, columns="condition", values="mean_over_layers_mae").reset_index()
    paired["is_native_style"] = paired["train_family"].eq(paired["test_family"])
    paired["single_minus_centroid_mae"] = paired["single_context"] - paired["context_centroid"]
    comparison = (
        paired.groupby(["model_alias", "architecture", "is_native_style"], as_index=False)
        .agg(
            mean_single_context_mae=("single_context", "mean"),
            mean_context_centroid_mae=("context_centroid", "mean"),
            mean_single_minus_centroid_mae=("single_minus_centroid_mae", "mean"),
            improved_cells=("single_minus_centroid_mae", lambda values: int((values > 0).sum())),
            cell_count=("single_minus_centroid_mae", "size"),
        )
    )
    coverage_summary = (
        coverage.groupby(["family", "partition"], as_index=False)
        .agg(
            independent_value_count=("source_value", "nunique"),
            minimum_contexts=("available_context_count", "min"),
            mean_contexts=("available_context_count", "mean"),
            maximum_contexts=("available_context_count", "max"),
        )
    )
    metrics.to_csv(output_dir / "selected_transfer_summary.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    means.to_csv(output_dir / "mean_over_relative_layers_cells.csv", index=False)
    paired.to_csv(output_dir / "paired_condition_cells.csv", index=False)
    comparison.to_csv(output_dir / "condition_comparison_summary.csv", index=False)
    coverage_summary.to_csv(output_dir / "context_coverage_summary.csv", index=False)
    metadata = {
        "schema_version": 1,
        "models": list(MODELS),
        "conditions": list(CONDITIONS),
        "metric_rows": int(len(metrics)),
        "mean_cell_rows": int(len(means)),
        "capacity_source": "single-context native-development selections from the 2026-04-20 sweep",
        "split": "split_00; 800 train, 100 development, and 100 test integer values",
        "relative_layers": sorted(float(value) for value in metrics["relative_layer"].unique()),
        "runs": runs,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(output_dir)


if __name__ == "__main__":
    main()
