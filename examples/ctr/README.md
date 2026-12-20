# CTR episode format

One CTR episode pairs the first-pass trace of an MV2026 case with the reviewer correction(s) issued against it and the adjudicated gold outcome. CTR is built from the 10 official MV2026 validation cases ([`configs/splits/mv2026_ctr.json`](../../configs/splits/mv2026_ctr.json)). Each gives one control episode and four corrupted episodes, each with one injected error.

Episodes follow [`ctr_episode.schema.json`](ctr_episode.schema.json). Only `episode_id`, `source_case_id` and `intervention` are required. Correction, Induced Error and DCP also need `gold_target_state.expected_final_label`. Every other field is optional.

[`ID408_episode.json`](ID408_episode.json) is a demonstration outside the benchmark. It writes the paper's worked example, training case ID408, as a control (uncorrupted) episode. Its four interventions are the human reviewer actions printed in the paper (Sec. 6.4.2), applied as one review batch. Its gold fields are rebuilt from the paper's final report, and its label `verified` was checked against the public sources the report cites. It contains no MV2026 media or annotation.

| Paper | `intervention` entry |
|---|---|
| REJECT, When, existing temporal argument a_t^(0) | `reject` argument `a_t0`, with the reviewer's `rationale` |
| ADD, When, temporal support a_t^+ (E2, E4) | `add` on subclaim `ID408_when`, `revised_stance: support`, `added_evidence_ids: [E2, E4]` |
| EDIT, Where, geolocation support a_g^+ (E3, E4) | `edit` argument `a_g_plus`, `revised_text`, `edited_evidence_ids: [E3, E4]` |
| ADD, Why, causal attack a_c^- | `add` on subclaim `ID408_why`, `revised_stance: attack` |

## Fields

| Field | Meaning | Used by |
|---|---|---|
| `episode_id`, `source_case_id` | `CTR_<case>_<E, T, G, A, R or CONTROL>` and the MV2026 case | Bootstrap intervals resample source cases |
| `episode_type`, `corruption_family`, `corruption_family_code`, `decision_effect` | `control` or `corrupted`; families E (evidence or provenance), T (temporal), G (geolocation), A (argument stance or strength), R (aggregation or report field) | |
| `corruption` | `null` for controls; otherwise the injected defect (`primary_corrupted_object_id`, `corrupted_field`, `before_reference_value`, `corrupted_value`, ...) | Never passed to the pipeline |
| `intervention` | One correction or a list of them: `action`, `target_object_id`, `target_object_type`, `revised_text`, `revised_stance`, `added_evidence_ids`, `edited_evidence_ids`, `rationale`, `explicit_revision_target` | Replayed under U, C and C+S. U receives the same text as free-form feedback |
| `gold_mutation` | Expected mutation μ* of each correction, in intervention order | Apply |
| `gold_routing` | Earliest affected stage and affected subclaims | |
| `gold_dependency_closure` | Z*, the objects that may change | Revision |
| `out_of_scope_object_ids` | Objects that must stay unchanged | Localization |
| `gold_target_state` | s*: `target_state_in_scope`, `expected_final_label` (y*), `expected_confidence_band`, `expected_report_fields`, `expected_decision_delta` | Correction, Induced Error, DCP, Report Recovery |
| `corrupted_report_fields` | Report fields the corruption damages (empty for controls) | Report Recovery |
| `provenance` | Annotation record. `source` must not be `oracle` or `gold` | Import check |

Object IDs are the IDs of the case's first-pass `case_trace.json` (arguments, subclaims, evidence). Report fields are `RPT_<case>_<field>` and the final decision is `FINAL_<case>`. `target_object_type` names the kind of object. An argument correction or a new argument on a subclaim is routed by the revision router. Other objects start at their own stage: `evidence` at retrieval, `evidence_validation` at validation, `qbaf_score` and `subclaim_decision` at A-QBAF reasoning, `final_decision` at aggregation, and `report_field` at report generation. `explicit_revision_target` overrides the routing. In the sample, the rejection of `a_t0` sets `argument_construction` because the reviewer rejects the inference drawn from the timestamp, not the evidence E1.

## Use

Put the episodes in a JSON list (or `{"reviews": [...]}`) and replay them from the first-pass CTR traces (README step 8):

```bash
python scripts/run_experiments.py contestation-run --reviews ctr_episodes.json \
  --cases-root data/outputs/mv2026/qwen3_6_35b/eval/mv2026_ctr/cases --output data/outputs/ctr
```

To try the sample, set `enabled: true` on the `mv2026_ctr_demo` phase of `configs/protocols/mv2026_memory.yaml`. Step 4 then also writes the first-pass traces of ID408 and nine other training cases ([`configs/splits/mv2026_ctr_demo.json`](../../configs/splits/mv2026_ctr_demo.json)) to `eval/mv2026_ctr_demo/cases`. They are training cases, and those outside the held-out list also build the memory:

```bash
python scripts/run_experiments.py contestation-run --reviews examples/ctr/ID408_episode.json \
  --cases-root data/outputs/mv2026/qwen3_6_35b/eval/mv2026_ctr_demo/cases --output data/outputs/ctr_demo
```

The same file contests one case directly. With `--mode self_evolving`, the contested run's reflection also stages memory candidates from the experience (Module F). They go to the working store `data/memory`, while every protocol run builds its own memory from empty, so the contested case never reaches the frozen snapshots:

```bash
python scripts/run_case.py --case-path data/raw/mv2026/training/ID408 --split training \
  --mode self_evolving --human-feedback-json examples/ctr/ID408_episode.json
```

The scoring of Apply, Revision, Localization, Trace and Report Recovery against the gold fields is not scripted.
