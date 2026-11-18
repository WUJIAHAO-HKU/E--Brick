# E²-Brick

E²-Brick generates brick structures by extending a supplied partial assembly, using a caption, category, and a frozen BrickGPT model. The paper's experiments and this implementation start with exactly four supplied bricks. The default generation budget allows up to 96 additional retained placements.

The method transfers construction order from retrieved training demonstrations, ranks checked continuation proposals, and can restore a suffix before installing a different program. Each retained prefix is independently replayed.

This repository implements E²-Brick on StableText2Brick and BrickGPT. It includes the shared executor, the linear preference head and its training workflow, the cached BrickGPT and upstream-policy controls, order and restoration controls, and the adapted STABLE checkpoint runner.

## Install

Use Python 3.11 on Linux. Create an isolated environment and install PyTorch 2.7.0 for your CUDA version, then install E²-Brick from this checkout.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[brickgpt,data]'
e2brick --help
```

The BrickGPT extra pins the upstream source commit and the primary package versions used by the original studies. The original stability formulation is run through PySCIPOpt. The upstream import requires `gurobipy`, and the SCIP solve requires no Gurobi license.

Model identities and hashes are recorded in [environment.json](src/e2brick/environment.json). The BrickGPT adapter and its Llama 3.2 base resolve from the Hugging Face cache. Access to the base checkpoint may require accepting its terms and authenticating with Hugging Face.

To prepare a fresh cache without changing an existing installation, set `HF_HUB_CACHE` to a dedicated directory. Download the revisions below and map each cached `main` reference to its pinned snapshot, since upstream BrickGPT resolves both repositories through `main`.

```bash
export HF_HUB_CACHE="$PWD/models/hub"
python - <<'PY'
from pathlib import Path

from huggingface_hub import snapshot_download

from e2brick.provenance import environment

identity = environment()["model_identity"]
pins = {
    identity["model"]: identity["adapter_revision"],
    "meta-llama/Llama-3.2-1B-Instruct": identity["base_revision"],
}
for repository, revision in pins.items():
    snapshot = Path(snapshot_download(repository, revision=revision))
    refs = snapshot.parents[1] / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(revision)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

## Smoke test

The supplied protocol uses a synthetic stack and a one-placement cap. On a matching CUDA environment, it exercises the real decoder and SCIP checker for the two E²-Brick arms and both BrickGPT controls. Use a new output directory for each invocation.

```bash
e2brick run examples/smoke_protocol.json --output runs/smoke
e2brick evaluate examples/smoke_protocol.json \
  --references examples/smoke_references.json \
  --trials runs/smoke/[0-9]*.json --baseline native_prefix_checked \
  --output runs/smoke_summary.json
```

The metrics describe only this synthetic input. The run command takes a Linux file lock. Use the same `--lock` path for processes that share a GPU.

## Prepare training resources

Use the official [StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick) TRAIN parquet shards at the revision recorded in `environment.json`. The selected TRAIN objects file contains `{"objects": [...]}` with each entry providing `id`, `object_id`, `category`, `caption`, four `prefix` placements, and the full `reference` placement sequence.

```bash
e2brick build-train-bank data/train/*.parquet --output data/train_bank.json
e2brick build-demonstrations data/train_objects.json --output data/train_demos.json
e2brick compile-programs data/train_demos.json --output data/train_programs.json
```

`build-demonstrations` qualifies an ordering of the supplied placements, greedily installs the first admissible placement among the next 24 remaining actions, and replays each retained prefix in a separate process. `compile-programs` includes complete demonstrations. A placement uses native BrickGPT syntax such as `2x4 (2,2,0)`.

For preference training, prepare retrieved inputs and a collection schedule for the selected TRAIN queries. Put the previous behavior-policy head in the protocol's `preference` field. `collect` accepts the demonstration file, samples the matched proposals at up to four starting states per object, and independently replays the observed native checks. `fit-preference` labels the checked comparisons using TRAIN references. `--historical-pairs` optionally accepts the earlier training artifact containing both `groups` and `pairs`. The fitter retains its model-versus-model comparisons.

```bash
e2brick collect data/collection_protocol.json --demonstrations data/train_demos.json \
  --output runs/collection
e2brick fit-preference data/collection_protocol.json --train-objects data/train_objects.json \
  --episodes runs/collection --output runs/ranker
```

## Inference and evaluation

An inference query provides `id`, `family` (`chair`, `table`, `bench` or `guitar`), `caption`, and exactly four starting placements in `prefix`. Provide `object_id` when querying a known training object so retrieval can exclude that object. `root` and `group` are optional identifiers for the trace. The query file is a JSON list.

```bash
e2brick qualify data/queries.json --output data/qualified_queries.json
e2brick retrieve data/qualified_queries.json --train-bank data/train_bank.json \
  --programs data/train_programs.json --output data/prepared_queries.json
```

The prepared file contains `contexts`, `goals`, and `programs`. Add a `schedule` as shown in the [example protocol](examples/smoke_protocol.json). Each trial has an `index`, query `context` ID, `seed`, `round`, `replicate`, and `arm`. Set `device` explicitly for CPU runs. The paper's online and audit budgets are the defaults in [study.py](src/e2brick/study.py), and can be overridden in `limits`.

- `trajectory_only` runs transferred programs and the goal-biased BrickGPT proposal. `no_experience` keeps the shared executor with model proposals only.
- `full_experience` also uses the fitted preference head. Embed its `preference.json` under `preference` in the protocol.
- `native_prefix_checked` preserves the upstream sampler and cross-brick cache and checks each placement before committing it.
- `original_brickgpt` uses the upstream final check and physics rollback within the shared outer budgets.
- For the order/restoration study, supply an `arm_configs` mapping whose entries define `order`, `program_repair`, and `reactive_repair`, a `program_variants` mapping for those orders, and an `rng_namespace`. Demonstration order uses the stored program index. Raster order sets each cell priority to `400*z + 20*y + x`.

Pass reference geometry to `evaluate` in a separate JSON file with `objects` containing `id` and `reference`. Evaluation requires every scheduled outcome and computes reference occupancy IoU, retained-path and final-only verification outcomes, planning and audit cost, and paired object-bootstrap intervals.

### STABLE baseline

Use a separate STABLE environment with PyTorch 2.7.0, Transformers 5.5.0, flash-linear-attention 0.4.2, fla-core 0.4.2, causal-conv1d 1.5.3.post1, and Triton 3.5.1, plus a lightweight E²-Brick install (`python -m pip install .`). Install CUDA-compatible builds of the attention kernels. Prepare the published `miniHui/STABLE` snapshot at the pinned revision in `environment.json`.

For a schedule containing `stable_shared_prior`, run the BrickGPT arms as above and run the STABLE arm from its separate environment. `--checker-python` points to the Python interpreter in the BrickGPT environment, which checks retained prefixes in a separate process.

```bash
e2brick run data/protocol.json --backend stable --stable-model models/STABLE \
  --checker-python /path/to/brickgpt-env/bin/python --output runs/stable
```

Supply numbered result files from both run directories to `evaluate` for a mixed schedule.

## Source and reproduction

[Source provenance](src/e2brick/source_provenance.json) records the original file hashes behind the packaged implementation. The shared executor, baseline adapters, and preference objective were extracted from the paper studies. The package adds a portable runtime and CLI. It excludes model weights, datasets, exact study input and result bundles, generated media, and historical operational scripts. Replaying the paper tables requires the separately held frozen cohorts, schedules, and training artifacts. BrickGPT and STABLE retain their upstream terms.
