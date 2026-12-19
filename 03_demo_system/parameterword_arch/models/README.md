# ParameterWord model code

[BlockWriter](writer.py) is the model entry point used by PW-Studio. It compiles one fact, stores its tensors and reads the masked document with the block enabled or disabled. The package runs independently of the evaluation scripts, benchmark files and browser server.

| Compiler | Argument | Trainable tensors per write | Initialization | Steps |
|---|---|---|---|---:|
| PW-LoRA | `lora` | Rank-32 updates to the last attention layer's query and value projections | Gaussian A and zero B | 120 |
| PW-LoRA (D2L_train) | `d2l` | Last layer of a generated rank-8 down-projection update | Frozen layerwise generator | 120 |
| PW-KV | `kv` | 32 key-value prefix positions per KV head in the last attention layer | Gaussian offsets on Qwen and direct prefixes on Llama | 144 |

## Run one write and read

From the repository root, install the [requirements](../../../requirements.txt) and prepare the local weights described in the [main guide](../../../README.md). Use one CUDA GPU. The example sends a short policy to the same writer used by Studio.

```bash
export PYTHONPATH="$PWD/03_demo_system"
export HF_HUB_OFFLINE=1
mkdir -p link/example
printf '%s\n' 'Employees must give 3 days of notice for annual leave. Employees must give 7 days of notice for sick leave. Employees must give 9 days of notice for parental leave.' > link/example/policy.txt
question='How many days of notice are required for annual leave? Answer with a number only.'

python -m parameterword_arch.models compile \
  --backbone qwen --compiler lora \
  --document link/example/policy.txt --question "$question" --answer 3 \
  --output link/example/annual

python -m parameterword_arch.models read --block link/example/annual --question "$question"
python -m parameterword_arch.models read --block link/example/annual --question "$question" --off
```

Choose `qwen` or `llama` and one of the three compiler arguments. Use a new output directory for each write. Only the D2L writer loads generator weights. To change the model directory, pass `--model-root PATH` before the subcommand.

The command checks registered-answer recall before saving `block.safetensors` and `block.json`. The metadata contains the masked text, prompt length, compiler, backbone, step count and tensor digest. Keep it private if the input is sensitive. The read command verifies the digest. The `--off` option uses the same masked text without activating the block. To perform protected edits, commit versions or roll back, use [PW-Studio](../../README.md).

## Implementation

- [Backbone](backbone.py) handles tokenization, greedy generation and projection hooks. Each writer owns its activation state. Serialize requests that share a writer.
- [Training configuration](config.py) defines the optimizer settings, anchor questions and regularization weights.
- [Local optimization](local.py) replays the final layer with cached inputs. Each write combines EOS-weighted target cross-entropy, anchor KL divergence and parameter regularization. The KV path anchors Qwen keys to the first visible key. Llama reads adjust key positions for a changed prompt length.
- [Generator](hypernetwork.py) maps contextual features to rank-8 factors for all 32 layers. [Refinement](refinement.py) optimizes the final pair while preserving the other 31 pairs. The backbone and generator remain frozen.
- [Tests](../../tests/test_models.py) exercise projection math, instance isolation, numeric spans and the command interface. The command tests use a stub writer to run without a GPU.
