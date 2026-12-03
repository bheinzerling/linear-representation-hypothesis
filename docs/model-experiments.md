# Model experiments

The experiment directories have separate environments:

| Directory | Python | Experiments |
| --- | --- | --- |
| `experiments/numerical/` | 3.12 | Numerical probes, complexity, prompt transfer, deletion, parity classification, and coefficient prediction |
| `experiments/properties/` | 3.13 | Property directions, prompt screening, and number-list steering |
| `experiments/individual_property_control/` | 3.13 | Complete nineteen-property experiment under both instruction formats |

Run `uv sync --locked` within the selected directory. Each directory includes
its source dependencies, configuration files, and resolved `uv.lock`. Model
runs require accelerator memory appropriate for the checkpoint and batch size.
Obtain checkpoints from their providers under the relevant access terms.

## Inputs and configurations

The [latest paper release](https://github.com/bheinzerling/linear-representation-hypothesis/releases/latest)
provides `model-inputs.tar.gz`, containing complete reusable prompt datasets,
fitted tensors, and intermediate results. Its contents and checksums are in
`data/manifests/model-inputs.json`. Extract it from the repository root:

```bash
uv run python scripts/prepare_model_inputs.py --download
```

The command downloads the asset when needed and verifies the archive and each
extracted file. It places the full inputs under the two experiment directories
and rejects conflicting files. Obtain checkpoints and large activation caches
separately.

The input manifest pins the asset URL and its SHA-256 checksum. The release
also contains the versioned reproduction sources, retrieval evidence,
and manuscript.

`data/numerical/reported_config.json` records the paper's comparison conditions.
Preserve checkpoint revisions, numerical precision, prompt partitions, and
selection settings for a matched rerun. The appendix complexity sweep uses
Llama 3.1 8B; the transfer sweep uses Llama 3 8B. The complexity configurations
for this distinction are in `configs/figure10_llama31_capacity_20260909/`.

## Transfer and complexity

From `experiments/numerical/`, the suite collects activations when its cache is
absent and fits the specified probes:

```bash
uv run python scripts/run_prompt_transfer_robustness_suite.py --model llama_3_2_1b --mode all
```

The other suite model keys are `llama_3_2_3b`, `llama_3_8b`, `olmo_3_7b_base`,
and `olmo_2_13b`. GPT-oss uses
`scripts/run_prompt_transfer_robustness_gpt_oss.py --model gpt_oss_20b --mode all`,
including its recorded deterministic-kernel exception. The comparison uses
eleven relative depths and five prompt variants.

`build_prompt_transfer_robustness_bundle.py` aggregates completed runs.
`run_source_value_probe_capacity_sweep_relative_layers.py` performs complexity
sweeps; `run_source_value_probe_prompt_style_transfer_relative_layers.py`
performs native and cross-prompt evaluation. Inspect each script's `--help`
for configuration and output options.

### Context averaging in Appendix E

The model-input archive supplies the prompt splits and the development-selected
probe settings used by both conditions. From `experiments/numerical/`, run the
following command for each of the six model aliases listed above:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run python scripts/run_prompt_style_context_centroid_relative_layers.py \
  --model llama_3_2_1b
```

The bundled configuration fixes the model revisions and eleven relative depths.
Variant zero supplies the single context. The other condition averages all
available registered contexts for each value. The two conditions use the same
values and probe settings. To aggregate the completed runs, use:

```bash
uv run python scripts/build_prompt_style_context_centroid_relative_layers_bundle.py \
  --input-root out/prompt_style_context_centroid_relative_layers \
  --output-dir out/context-averaging
```

The [figure renderer](../figures/README.md) checks the layer means against the
9,900 saved metrics and draws the comparison without loading the models.

## Online description length

The appendix MDL experiment uses the 73 settings in
`experiments/numerical/configs/probe_mdl_roster.json` and the original
800/100/100 value partition in `probe_mdl_split.json`. From
`experiments/numerical/`, inspect the plan or refit probes on the layer-10
Llama-3.1-8B activation cache:

```bash
uv run python scripts/run_figure3_probe_mdl.py --device cpu --plan-only
uv run python scripts/run_figure3_probe_mdl.py --device cpu \
  --repr-npz /path/to/source_token_representations.npz \
  --allow-new-activations
```

The cache and its adjacent `metadata.json` follow the numerical collection
format: `activations`, `source_values`, `style_ids` and `x_values`, with twenty
`addition_formula_rhs_source` contexts per integer. The runner averages in
float32 before fitting in float64. The reference cache hash and all source
package versions are recorded in `data/probe_mdl/protocol.json` at the repository
root. A regenerated cache has a new recorded hash; the flag above permits
that new input. Exact reference-cache reruns omit the flag.

The runner fits probes and recalibrates each prefix from already transmitted
labels, resetting classifier initialization to seed 1729. It writes block
observations, held-out predictions, source hashes and completion records under
`out/figure3-probe-mdl/`. CUDA fitting uses `--device cuda` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. No language model is loaded by this runner;
activation collection uses the numerical model sources described above.

The root CPU workflow reproduces the published aggregations directly from
the released per-example observations; see [the data guide](../data/probe_mdl/README.md).

## Deletion

The model-input artifact provides the ten prepared deletion bundles. From the
numerical directory:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run python scripts/run_rank41_deletion.py --plan-only
uv run python scripts/run_rank41_deletion.py
```

The planner checks input hashes and enumerates 980 shards: ten splits, seven
tasks, and fourteen intervention conditions. Completed shards are resumed.
`analyze_rank41_deletion.py` aggregates the results. To fit new bases and
controls from newly collected activations, use `prepare_rank41_deletion.py`.

## Parity classification and enumeration

From the numerical directory:

```bash
uv run python scripts/run_parity_probe_causal_contextualization.py --output-dir out/parity_classification_replay --no-local-files-only
```

This runner imports prompt construction and scoring from the sibling
`experiments/properties/src/` directory.

From `experiments/properties/`, replay the enumeration condition with:

```bash
uv run python scripts/run_number_property_list_steering.py \
  --model Qwen/Qwen3.6-27B \
  --property parity \
  --behavior-run-dir out/number_property_list_filter/qwen3_6_27b_parity_corrected_v1 \
  --direction-run-dir out/digit_parity_steering_cross_model/full_v1/qwen3_6_27b \
  --output-dir out/parity_enumeration_replay --no-local-files-only
```

Direction fitting and selection use `run_olmo_number_property_steering.py`.
The recorded enumeration seed is 20260718; the value-disjoint direction-fit
seed is 1729. The included screening sources construct the evaluation lists.

## Coefficient prediction

The numerical sources include the following dependency sequence for collecting
new activations and fitting the intermediate objects:

| Stage | Script under `experiments/numerical/scripts/` |
| --- | --- |
| Numerical intervention panel | `run_source_value_probe_manifold_steering.py` |
| Property directions and split bases | `run_figure1_bag_of_features_steering.py`, `run_property_probe_training_scheme_comparison.py` |
| Target-informed patches and intervention bases | `run_figure1_oracle_property_scaling.py`, `run_figure1_best_in_span_causal_ceiling.py` |
| Ordered property blocks | `run_figure1_owner_block_prefix_steering.py`, `run_figure1_oracle_block_replacement.py` |
| Joint coefficient prediction | `run_direct_oracle_coordinate_regression.py` |

Use each entry point's `--help` for stage and output options. The CPU evidence
contains all 1,200 held-out coefficient-prediction rows and the summary from the
separate output-scored search. Their input information, doses, and reused target
values are documented in the numerical data guide and manuscript.

## Figure 7 decoding and interventions

The individual-prompt probes are fitted on 800 training values and evaluated
on 100 development source prompts, with twenty target replacements each.
The prediction-corrected edit subtracts the current probe prediction from the
target code before applying the probe pseudoinverse. Post-edit probe predictions
are checked after application in FP16.

First install the complete prompt and replacement-panel inputs with
`uv run python scripts/prepare_model_inputs.py --download` from the repository
root. From `experiments/numerical/`, prepare and execute the matched comparison:

```bash
uv run python scripts/prepare_figure7_matched_inputs.py --model-path /path/to/checkpoint --output out/figure7_inputs
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run python scripts/run_figure7_matched_probes.py --inputs out/figure7_inputs --model-path /path/to/checkpoint --output out/figure7_run
```

The matched run collects fresh activations and requires no historical
activation cache. For the separate historical comparison, add
`--historical-repr-npz /path/to/source_token_representations.npz` to the
preparation command. The manifest binds that archive's hash and derived
centroids; the comparison leaves probe fitting and interventions unchanged.
`data/numerical/figure7_model_sources.json` retains original execution hashes
and records revised reproduction hashes separately.

The release includes fitting, validation and export sources. The complete CPU observations are in
`data/figures/numerical_sufficiency_atlas/individual_prompt_fits/`.
The root numerical workflow verifies all eight conditions and post-edit probe
targets and writes the prediction and intervention diagnostics to `out/reproduction/`.

The appendix property-control observations are in `data/individual_property_control/`.
Its CPU calculation independently replays both formats' saved outputs, baseline
qualification, development selections, paired controls, and bootstrap intervals.
The full nineteen-property enumeration identifies seven properties under the
caption's observed-rate rule. The [property-control guide](individual-property-control.md)
documents the complete configuration and model-execution commands.
