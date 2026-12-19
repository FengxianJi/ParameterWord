# Experiment guide

Run the drivers from the repository root. Use `bash 03_demo_system/studio.sh script.py ...` to load the same Python paths as the demo. The wrapper accepts a script path in place of the server command. Keep each experiment in its own working directory because several drivers resume from existing outputs.

## Inputs and outputs

The benchmark loader expects a local `data/` directory containing the original split and the five-group expansion. It verifies file digests against the supplied receipt. Run `python investllm/pwd2l_data.py` to validate the lifecycle requests before allocating GPUs. Generated artifacts go under `link/investllm/`. The controlled routing comparison also reads local probes from `link/investllm/rank128/questions.json` and previously compiled rank partitions.

## Main evaluation

The evaluation uses local GPU indices 0 through 3 for drivers that iterate over every fourth document. A single worker only processes its own shard. The recorded protocol uses the following stages.

1. Run the baseline drivers `base5x.py` and `base5x_static.py` for both backbones. Aggregate with `base5x_score.py`.
2. Use `pwd2l_run.py train` to prepare the original Qwen adapter cache. Generate the direct controls with `pwd2l_arbs.py` for both backbones. Run `pwd2l_1x.py` for each backbone, then `pwd2l_1x_score.py`. Run `pwd2l_5x.py` for each backbone before `pwd2l_5x_score.py`.
3. The reader stages use `pwd2l_reader.py`, `pwd2l_examples.py` and `pwd2l_structure.py`. The local writers use `pw_guard.py` and `pw_guard_kv.py`. The Llama KV path also uses `pw_guard_align.py`. Use `pw_soft.py` for the mixed read policy and `pw_soft_score.py` for aggregation. The main scores depend on the original reader choices and per-version artifacts.
4. For supplementary analyses, `supp_blocks.py` compares block activation settings. `reviewer.py` evaluates full-source access. `supp_studio.py` exercises isolated transaction sessions and process recovery.

## Paired validation

The independent replay requires the local benchmark for overlap checks and a local SQuAD v1.1 training file at `link/investllm/gate_new/raw/train-v1.1.json`. Start in a fresh workspace. The following serial example uses one visible GPU. Each backbone processes two disjoint article shards.

```bash
set -e
export LOCAL_RANK=0
python investllm/gate_fresh_data.py
for model in qwen llama; do
    for shard in 0 1; do
        python investllm/gate_fresh.py "$model" "$shard"
    done
    python investllm/gate_fresh_pair.py "$model"
done
python investllm/gate_fresh_score.py
python investllm/gate_fresh_pair_score.py
```

The replay checks two neighboring questions before publication. Four separate held-out questions define regressions. A failed target or a held-out regression makes a proposal unsafe. UA divides accepted unsafe proposals by all unsafe proposals. EU divides accepted safe proposals by all proposals. The conditional rule is exploratory. The interactive interface offers target-only and full validation.
