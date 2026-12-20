# SEMV: Self-Evolving Multimedia Verification through Memory Consolidation of Contestation Experiences

![SEMV](banner.png)

SEMV verifies image and video claims with evidence-grounded support and attack arguments. It scores the arguments with an arena-based quantitative bipolar argumentation framework (A-QBAF), lets a reviewer contest any intermediate step, and consolidates verified experience into an external memory without updating model weights. This repository contains the code and configurations to reproduce the paper.

| Module | Code |
|---|---|
| A. Input canonicalization | `src/ingestion/` |
| B. Media evidence extraction | `src/processing/` |
| C. Claims, memory and external retrieval | `src/planning/`, `src/memory/memory_retriever.py`, `src/retrieval/` |
| D. Argumentation and A-QBAF | `src/argumentation/`, `src/qbaf/` |
| E. Decision, uncertainty and contestation | `src/aggregation/`, `src/contestation/` |
| F. Memory consolidation | `src/reflection/`, `src/memory/` |
| Evaluation | `src/evaluation/`, `src/experiments/`, `scripts/` |

## Installation

SEMV requires Python 3.11 to 3.13, [FFmpeg](https://ffmpeg.org) and [ExifTool](https://exiftool.org).

```bash
git clone https://github.com/Analytics-Everywhere-Lab/SEMV.git && cd SEMV
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

The paper used ExifTool 13.25, FFmpeg 7.1.1, PySceneDetect 0.6.6, PaddleOCR 3.3.2, faster-whisper 1.1.1, ImageHash 4.3.2, open-clip-torch 2.32.0, FAISS 1.9.0, vLLM 0.24.0 and PyTorch 2.11.0 (Supplementary Table S4).

### Models

Serve each model with [vLLM](https://docs.vllm.ai) in a separate environment and set its endpoint in `.env`.

| Role | Models | Variables |
|---|---|---|
| Backbone (all agents and the VLM analyzer) | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Gemma4-31B, InternVL3.5-38B, Nemotron-3-Nano-Omni-30B | `VLLM_*` for `run_case.py` and `run_protocol.py`, `SEMV_<MODEL>_*` for `run_experiments.py` |
| Memory builder | [GLM-4.6V-Flash](https://huggingface.co/zai-org/GLM-4.6V-Flash) | `SEMV_MEMORY_BUILDER_*` |

```bash
vllm serve Qwen/Qwen3.6-35B-A3B --port 8000 --max-model-len 131072
vllm serve zai-org/GLM-4.6V-Flash --port 8001
```

### Optional components

- **TruFor forensics.** Clone [TruFor](https://github.com/grip-unina/TruFor) into `external/TruFor`, place `trufor.pth.tar` in `external/TruFor/TruFor_train_test/pretrained_models/` and set `SEMV_FORENSIC_ENGINE=trufor`. Without it, SEMV uses its built-in forensic checks.
- **Live retrieval.** Web, news (GDELT) and geocoding (Nominatim) retrieval are off by default and enabled with `SEMV_ENABLE_*` (`configs/tools.yaml`). Requests refused by these services are recorded as retrieval gaps in `report.md` and `blocked_requests.json`.

## Data

The datasets are not redistributed. Everything under `data/` stays local.

| Dataset | Access | Location |
|---|---|---|
| COSMOS ([Aneja et al., 2023](https://doi.org/10.1609/aaai.v37i12.26648)) | Request form in the [COSMOS repository](https://github.com/shivangi-aneja/COSMOS) | `data/raw/cosmos/annotations/{train,val,test}_data.json` and `data/raw/cosmos/{train,val,test}/` |
| MV2026 ([Dang-Nguyen et al., 2026](https://doi.org/10.1145/3805622.3812604)) | Grand Challenge on Multimedia Verification organizers | `data/raw/mv2026/training/<case_id>/` and `data/raw/mv2026/val/<case_id>/` |
| CTR | Authors, upon reasonable request (without MV2026 media) | Episodes in the format of [`examples/ctr`](examples/ctr) |

COSMOS test results use the official labels. Training and validation records are labelled by the pairing rule of Sec. 5.1.

```bash
python scripts/prepare_cosmos.py --split test
python scripts/prepare_cosmos.py --split train --pairing-rule
python scripts/prepare_cosmos.py --split val --pairing-rule
python scripts/validate_datasets.py --skip-mv2026
```

For MV2026, list the 10 held-out validation cases in `data/splits/mv2026_heldout.json` as `{"case_ids": [...]}`. The other 40 training cases build the MV2026 memory. CTR uses the 10 official validation cases ([`configs/splits/mv2026_ctr.json`](configs/splits/mv2026_ctr.json)).

## Reproducing the paper

Outputs are written to `data/outputs/`. Each case folder holds the evidence, arguments, A-QBAF graphs, trace, `report.json` and `report.md`. The constants of Supplementary Table S3 are the defaults in `configs/` and `src/`.

### 1. Fixed splits

Build the 500-case analysis subset and the 1,200-case memory-learning set.

```bash
python scripts/run_experiments.py prepare-stability-subset --config configs/experiments/stability.yaml
```

### 2. COSMOS (Tables 3, 6, 7, S5, S6 and Fig. 7)

GLM-4.6V-Flash builds memory from the 1,200 learning cases, starting from empty memory. The frozen snapshot is then evaluated on the 1,700 test cases with and without memory. Run once per memory policy of Table 7.

```bash
for p in episodic_only episodic_plus_mu episodic_plus_mu_vc episodic_plus_mu_vc_cr; do
  python scripts/run_protocol.py --config configs/protocols/cosmos_memory.yaml \
    --memory-policy $p --output-dir data/outputs/memory/$p
done
```

For the other backbones, set `evaluation.protocol.frozen_memory_snapshot` to `data/outputs/memory/episodic_plus_mu_vc_cr/memory/snapshots/episodic_plus_mu_vc_cr`, point `VLLM_*` at the backbone and run with `--protocol static`. Setting `frozen_evidence_dir` to the `cases/` folder of a first run replays the same retrieval cache in every condition.

Compare each backbone with Tran et al. (Table 3) by Wilson intervals, a two-proportion z-test and the worst-case McNemar bound, Holm-adjusted. Each `--run` takes an evaluation folder or a `correct/total` count.

```bash
python scripts/compare_with_baseline.py --run Qwen3.6=data/outputs/memory/episodic_plus_mu_vc_cr/eval/cosmos_test \
  --run Nemotron3=<eval folder> --run Gemma4=<eval folder> --run InternVL3.5=<eval folder>
```

### 3. Duplicate audit (Sec. 5.2)

```bash
python scripts/audit_leakage.py
```

### 4. MV2026 (Tables 4 and 5)

Run once per backbone. The run evaluates the held-out validation cases and writes the first-pass CTR traces to `eval/mv2026_ctr/cases`.

```bash
python scripts/run_protocol.py --config configs/protocols/mv2026_memory.yaml --output-dir data/outputs/mv2026/<backbone>
```

For the official challenge cases, write the report that the organizers' judges score.

```bash
python scripts/run_case.py --case-path data/raw/mv2026/<split>/<case_id> --split <split> --mode test
```

### 5. Repeatability (Table S7)

Seeds 0, 1 and 2 replay one sealed retrieval cache.

```bash
python scripts/run_experiments.py run --config configs/experiments/collect_evidence.yaml
python scripts/run_experiments.py seal-stability-evidence --config configs/experiments/stability.yaml \
  --from data/outputs/experiments/collect_evidence/runs/*/cases
python scripts/run_experiments.py preflight --config configs/experiments/stability.yaml
python scripts/run_experiments.py run --config configs/experiments/stability.yaml
python scripts/run_experiments.py aggregate --config configs/experiments/stability.yaml
```

### 6. Reasoning ablation (Fig. S2)

```bash
python scripts/run_experiments.py run --config configs/experiments/reasoning_ablation.yaml
python scripts/run_experiments.py aggregate --config configs/experiments/reasoning_ablation.yaml
```

### 7. Sensitivity (Fig. S1)

Decision bands and strength weights are varied with the evidence and memory fixed. Promotion and verification thresholds are varied by rebuilding memory.

```bash
python scripts/run_experiments.py run --config configs/experiments/sensitivity.yaml
python scripts/run_experiments.py aggregate --config configs/experiments/sensitivity.yaml
for p in promotion_minus_0.05 promotion_plus_0.05 theta_v_0.50 theta_v_0.70; do
  python scripts/run_protocol.py --config configs/protocols/cosmos_sensitivity.yaml \
    --memory-policy $p --output-dir data/outputs/sensitivity/$p
done
```

### 8. Contestation on CTR (Fig. 8 and Table 8)

Each episode is replayed from the Qwen3.6 first-pass trace of step 4 under three configurations. These are unstructured feedback with a global rerun (U), causal routing to the earliest affected stage (C) and scoped causal revision (C+S).

```bash
CASES=data/outputs/mv2026/qwen3_6_35b/eval/mv2026_ctr/cases
python scripts/run_experiments.py contestation-export --cases-root $CASES --output data/outputs/ctr/packs
python scripts/run_experiments.py contestation-run --reviews <ctr_episodes.json> --cases-root $CASES \
  --output data/outputs/ctr
```

`contestation_metrics.json` reports Correction, Induced Error and DCP with cluster-bootstrap 95% intervals, the median Revision Time and the median Recomputation Avoided relative to U. [`examples/ctr`](examples/ctr) documents the episode format and includes a demonstration on training case ID408.

### 9. Cost (Table S8)

Every run writes `telemetry.jsonl` with one event per LLM call, giving its tokens, latency, case and pipeline stage. `SEMV_MAX_WORKERS` sets the number of parallel requests per case (1, 2, 4 and 8 in the paper).

## Tests

```bash
pytest
```

## License

The code is released under the [MIT License](LICENSE). COSMOS, MV2026, the CTR annotations, the model weights and TruFor keep their own terms.

## Citation

A BibTeX entry will be added on publication.
