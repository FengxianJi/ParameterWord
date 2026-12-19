# ParameterWord: Editable Document Adapter Maintenance

ParameterWord is a research prototype for editing facts stored in model parameters. An editor can compile a fact, propose a revision, check its effect on other answers, and inspect or restore a previous version. PW-Studio exposes these operations in a browser.

[Three-minute walkthrough](video/PW-Studio-Walkthrough.mp4) · [Full presentation](video/ParameterWord_Extended.mp4) · [English transcript](video/Narration_Extended.md) · [Studio guide](03_demo_system/README.md)

The walkthrough follows a policy revision across two sessions. It shows a rejected edit, a successful update, a historical read and a rollback. The recording uses captured interface states with shortened waits. English subtitles are available for the [walkthrough](video/PW-Studio-Walkthrough.en.srt) and [full presentation](video/ParameterWord_Extended.en.srt).

## Start with the tests

Use Linux and Python 3.12. Run all commands from the repository root. Install a PyTorch build compatible with your hardware before installing the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash 03_demo_system/studio.sh -m pytest -q -rs 03_demo_system/tests
```

The tests exercise version publication, failed updates, historical reads, rollback, the HTTP API and session creation for all six configurations. The deterministic checks use local fixtures and require no model weights. Three optional equivalence checks use a separate reference implementation and skip when it is absent.

## Run PW-Studio

```bash
bash 03_demo_system/studio.sh
```

Open `http://127.0.0.1:7860` on the host running the server. The UI and health endpoint work on CPU. Live compilation and model queries require a CUDA GPU, a compatible backbone and its matching generator checkpoint. Model loading is offline. The current worker initializes the generator for every compiler on a given backbone.

| Local directory or file pattern | Purpose |
|---|---|
| `link/models/Qwen3.5-4B/` | Qwen backbone and tokenizer |
| `link/models/Llama-3.1-8B/` | Llama backbone and tokenizer |
| `link/models/ParameterWord/*/qwen*/best_dev.safetensors` | Qwen generator weights |
| `link/models/ParameterWord/*/llama*/best_dev.safetensors` | Llama generator weights |

Provide one matching checkpoint per backbone. Set `PW_OUTPUT_ROOT` to choose a private session directory. Set `PW_PYTHON` to select a Python executable. The [Slurm example](03_demo_system/studio.slurm) requests one GPU and inherits the submission environment.

## How a revision works

1. **Compile.** The writer masks the registered answer in the prompt and fits a local update with the backbone frozen. PW-LoRA fits low-rank factors. PW-LoRA (D2L_train) refines generated factors. PW-KV learns key-value prefixes.
2. **Validate.** Studio checks target recall. Full Gate also checks protected spans and compares answers with the candidate disabled and enabled. These checks can miss regressions.
3. **Publish.** A successful write records a version and updates the active binding. A historical read leaves the current version unchanged. Rollback publishes a new version that references a previous block.

## Paper and code

| Paper component | Implementation |
|---|---|
| Studio and version management | [Browser API](03_demo_system/demo/backend/main.py), [workbench](03_demo_system/demo/backend/engine.py), [catalog](03_demo_system/parameterword_arch/control_plane/cow_catalog.py) |
| Three compilers | [Studio writer](03_demo_system/demo/backend/writers.py), [LoRA](investllm/pw_guard.py), [D2L refinement](investllm/pwd2l_tune.py), [KV](investllm/pw_guard_kv.py) |
| Adaptive Rank Block Scheduling | [Rank selection](investllm/hier_arbs_final.py), [router comparison](investllm/hier_router_compare.py), [read path](investllm/pwd2l_arbs.py) |
| Main evaluation | [Lifecycle scenarios](investllm/pwd2l_data.py), [baselines](investllm/base5x.py), [guarded reads](investllm/pw_soft.py), [group statistics](investllm/pwd2l_5x_score.py) |
| Validation | [Interactive gate](03_demo_system/demo/backend/edit_gate.py), [paired activation](investllm/gate_fresh_pair.py), [replay metrics](investllm/gate_fresh_pair_score.py) |
| Supplementary experiments | [Block controls](investllm/supp_blocks.py), [full-source reads](investllm/reviewer.py), [transactions](investllm/supp_studio.py), [live validation](investllm/reviewer_live.py) |

Target recall measures the registered question after supervised compilation. The block controls use separate questions to assess transfer. The paired validation study deliberately forces activation and uses separate control and held-out questions. Its unsafe acceptance rate is conditional on unsafe proposals. It should be interpreted separately from the main evaluation's regression rate.

The public release includes code and demonstrations. Evaluation records, model weights, saved sessions and experiment caches remain external. The experiment drivers require these inputs for full numerical reproduction. See the [experiment notes](investllm/README.md) for dependencies and evaluation order.
