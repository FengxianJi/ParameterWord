# ParameterWord evaluation data

The release preserves the original JSONL files. Run the following checks from the repository root with Python 3.12 and Node.js 20.

```bash
python data/verify.py
python data/full130_train_dev_test/scripts/validate_full130_corpus_20261110.py
node data/test5x_expanded/scripts/validate_test5x.mjs
python investllm/pwd2l_data.py
```

| Collection | Documents | Edits | Questions |
|---|---:|---:|---:|
| Original corpus | 130 | 891 | 6,237 |
| Five-group evaluation | 75 | 380 | 2,660 |

The original split allocates 100, 15 and 15 documents to training, development and testing. Of the 100 training documents, 97 have edit events. The five-group evaluation includes the original test group and four additional groups of 15 documents each. Each group has 76 edits. Do not count the original test group twice.

Each event has one target, three preservation questions and three boundary questions. Join events by event ID. The normalized records follow the same order as the probes. Source probe IDs can recur across edits. In the original training split, 71 control records across 43 events have empty source-sentence annotations. The development split and all five evaluation groups have complete annotations. The validators report the original records without imputing missing evidence.

The construction scripts require separately prepared source corpora. The validators run against the included files. The files under `test5x_expanded/summary/` are historical benchmark aggregates. They predate the final compiler and reader experiments.

## Studio experiments

The [case definitions](studio/cases.json) specify 12 demonstration edits and 36 numeric policy edits. The [routing probes](studio/questions.json) are for the separate controlled routing experiment. Run the following command to score the bundled Studio records without loading a model.

```bash
python investllm/table10_score.py --recorded
```

To run the Studio experiment from scratch, configure the checkpoints described in the [main guide](../README.md). Each shard starts a fresh worker. The serial example requires one visible GPU. Use an empty experiment output directory for a new run.

```bash
set -e
export LOCAL_RANK=0
for model in qwen llama; do
    for shard in 0 1 2 3; do
        bash 03_demo_system/studio.sh investllm/table10_run.py "$model" "$shard"
    done
done
python investllm/table10_score.py --audit
```

The audit checks the version pointer, block bindings and hashes on disk. The public records exclude session identifiers, private state and model tensors. Recorded replay recomputes answer matches, eligibility and the gate decision from saved predictions. It cannot independently verify disk state.
