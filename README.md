# ParameterWord: Editable Document Adapter Maintenance

**English** · [简体中文](README.zh-CN.md)

ParameterWord is a research prototype for editing facts stored in model parameters. An editor can compile a fact, propose a revision, check its effect on other answers, and inspect or restore a previous version. PW-Studio exposes these operations in a browser.

[Watch the 1 min 59 s demonstration](video/ParameterWord.mp4) · [Model code and training instructions](models/README.md) · [Studio guide](03_demo_system/README.md)

The demonstration follows a leave policy through two editing sessions. It shows how Studio rejects a revision, publishes a corrected draft, reads an earlier version and restores it. The video uses captured interface states with shortened waits, English narration and embedded captions.

## Models and datasets

| Resource | Contents |
|---|---|
| [Trained checkpoints on Hugging Face](https://huggingface.co/mllmagent/ParameterWord) | ParameterWord's trained D2L generator checkpoints for Qwen3.5-4B and Llama-3.1-8B. Download the checkpoint matching your backbone. |
| [Full ParameterWord dataset on Hugging Face](https://huggingface.co/datasets/mllmagent/ParameterWord) | Full benchmark release. See the [dataset guide](data/README.md) for splits, evaluation groups and validation commands. |

The generator checkpoints are used by PW-LoRA (D2L_train). Download the Qwen or Llama base model separately for live compilation. If Hugging Face requests authentication, sign in with an account that has access to the repository.

## Quick start

### Run the tests

Use Linux and Python 3.12. Run all commands from the repository root. Install a PyTorch build compatible with your hardware before installing the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash 03_demo_system/studio.sh -m pytest -q -rs 03_demo_system/tests
```

The tests exercise version publication, failed updates, historical reads, rollback, the HTTP API and session creation for all six configurations. The deterministic checks use local fixtures and require no model weights. Three optional equivalence checks use a separate reference implementation and skip when it is absent.

### Launch PW-Studio

```bash
bash 03_demo_system/studio.sh
```

Open `http://127.0.0.1:7860` on the host running the server. The UI and health endpoint work on CPU. Live compilation and model queries require a CUDA GPU and the selected backbone. Model loading is offline. Only PW-LoRA (D2L_train) requires a matching generator checkpoint in Studio.

| Local directory or file pattern | Purpose |
|---|---|
| `link/models/Qwen3.5-4B/` | Qwen backbone and tokenizer |
| `link/models/Llama-3.1-8B/` | Llama backbone and tokenizer |
| `link/models/ParameterWord/*/qwen*/best_dev.safetensors` | Qwen generator weights |
| `link/models/ParameterWord/*/llama*/best_dev.safetensors` | Llama generator weights |

For D2L compilation, provide one matching checkpoint for the selected backbone. Set `PW_OUTPUT_ROOT` to choose a private session directory. Set `PW_PYTHON` to select a Python executable. The [Slurm example](03_demo_system/studio.slurm) requests one GPU and inherits the submission environment.

## How a revision works

1. **Compile.** The writer masks the registered answer in the prompt and fits a local update with the backbone frozen. PW-LoRA fits low-rank factors. PW-LoRA (D2L_train) refines generated factors. PW-KV learns key-value prefixes.
2. **Validate.** Studio checks target recall. Full Gate also checks protected spans and compares answers with the candidate disabled and enabled. These checks can miss regressions.
3. **Publish.** A successful write records a version and updates the active binding. A historical read leaves the current version unchanged. Rollback publishes a new version that references a previous block.

## Paper and code

| Paper component | Implementation |
|---|---|
| Studio and version management | [Browser API](03_demo_system/demo/backend/main.py), [workbench](03_demo_system/demo/backend/engine.py), [catalog](03_demo_system/parameterword_arch/control_plane/cow_catalog.py) |
| Three compilers | [Block writer](models/writer.py), [PW-LoRA and PW-KV](models/local.py), [generator](models/hypernetwork.py), [D2L refinement](models/refinement.py) |
| Adaptive Rank Block Scheduling | [Rank selection](investllm/hier_arbs_final.py), [router comparison](investllm/hier_router_compare.py), [read path](investllm/pwd2l_arbs.py) |
| Main evaluation | [Lifecycle scenarios](investllm/pwd2l_data.py), [baselines](investllm/base5x.py), [guarded reads](investllm/pw_soft.py), [group statistics](investllm/pwd2l_5x_score.py) |
| Validation | [Interactive gate](03_demo_system/demo/backend/edit_gate.py), [paired activation](investllm/gate_fresh_pair.py), [replay metrics](investllm/gate_fresh_pair_score.py) |
| Supplementary experiments | [Block controls](investllm/supp_blocks.py), [full-source reads](investllm/reviewer.py), [transactions](investllm/supp_studio.py), [live validation](investllm/reviewer_live.py) |

Target recall measures the registered question after supervised compilation. The block controls use separate questions to assess transfer. The paired validation study deliberately forces activation and uses separate control and held-out questions. Its unsafe acceptance rate is conditional on unsafe proposals. It should be interpreted separately from the main evaluation's regression rate.

The [benchmark and Studio records](data/README.md) include the original corpus, the five-group evaluation, the Studio case definitions and the paired predictions for the live validation table. The [experiment notes](investllm/README.md) describe the evaluation order. Model weights, private sessions and intermediate caches remain external.
