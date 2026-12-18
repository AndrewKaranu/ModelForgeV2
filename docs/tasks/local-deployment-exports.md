# Local deployment exports

After a training run succeeds, open **Runs → Model → Deployment exports**.

| Pick | What you get | Use it with |
| --- | --- | --- |
| Download adapter ZIP | Existing small PEFT adapter, tokenizer and provenance. Requires the exact base revision. | PEFT / the locked ModelForge runtime |
| Build Safetensors ZIP | Standalone merged 16-bit weights and tokenizer in `model/`, with training provenance in `modelforge-source.json`. | Transformers and compatible Safetensors loaders |
| Build GGUF | Standalone Q4_K_M text model produced by llama.cpp. | llama.cpp and compatible local runners |
| Import into local Ollama | Builds or reuses the GGUF and registers it on the controller host’s Ollama. The Model tab gives the exact `ollama run` command. | Ollama bound to `127.0.0.1:11434` |

### One-time setup on the controller host

1. Configure the [locked training runtime](../development.md#train-with-unsloth) on Linux/WSL2. Export and verification run on the CPU, without importing Unsloth or claiming the GPU. The exact pinned base must already be cached as a complete dense Transformers Safetensors checkpoint. If the run pinned a prequantized-only base (including the built-in 4-bit Llama, Gemma and Qwen checkpoints), use its adapter ZIP; ModelForge does not fetch or substitute a different base. Builds need system RAM for the dense weights and temporary copies, and free disk for staged output. The merge checks a conservative floor of three times the decoded dense weight size plus 1 GiB for both RAM and disk. Exports never download a base, install packages, or use tokens.
2. For GGUF or Ollama, set up a trusted checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp), install its model-conversion Python requirements in a separate environment, and build `llama-quantize`. Before starting ModelForge, set the absolute paths (examples):
   ```sh
   export MODELFORGE_GGUF_CONVERTER=/opt/llama.cpp/convert_hf_to_gguf.py
   export MODELFORGE_GGUF_PYTHON=/opt/llama-tools/.venv/bin/python
   export MODELFORGE_GGUF_QUANTIZER=/opt/llama.cpp/build/bin/llama-quantize
   ```
   If the converter’s requirements are already installed in the training runtime, `MODELFORGE_GGUF_PYTHON` can be omitted. No compiler or converter is installed or run until you request a build. ModelForge does not accept paths or commands from the browser.
3. For Ollama, run a recent [local Ollama](https://docs.ollama.com/import) on the **same host** as ModelForge. A browser elsewhere, such as on Windows accessing a WSL2 controller, doesn’t change that requirement. No registry push/pull is part of import. The import uses a versioned name derived from the published artifact. It adopts an existing registration only if Ollama’s generated Modelfile identifies the exact GGUF blob and no separate adapter. This recovers a lost response or local receipt without a second create. Avoid creating the same name concurrently in another client: Ollama has no atomic create-if-absent. Reopening the tab or choosing **Recheck Ollama** checks for a deleted or changed registration. A removed registration can be imported again.

### What is and isn't verified

- The source adapter must pass existing publication and file checks. Plain Transformers loads the exact dense base offline. PEFT requires every adapter tensor to match and merges with its safe merge check. ModelForge then checks all Safetensors headers, shard mappings and the recorded weight precision and uses a separate, unpatched Transformers process to require a full reload, finite weights, matching token IDs, and logits close to the exact base plus adapter on two bounded prompts (absolute tolerance 0.25, relative tolerance 0.03, RMSE at most 0.12). This is a guard against drift, not a guarantee of parity for all inputs. A failed check prevents ZIP publication, conversion and Ollama registration. Outputs from the older unverified builder are not reused. GGUF uses an explicitly configured local converter. Before every download or registration, ModelForge hashes the exact artifact; a large download can take time to begin. Download clients can resume a single verified byte range with its ETag.
- Builds continue after the browser closes while the controller runs. Completed exports survive restart. If the controller stops mid-build, restart and retry the same artifact; that build cleans abandoned scratch that is no longer in use. This will not remove older build directories or Ollama tags from the previous exporter.
- The merge uses the recipe’s pinned dense checkpoint, not its training-time quantized representation. Numerical behavior can differ even with the exact same revision. ModelForge exports the training tokenizer and its fixed template arguments, but a runner can override that template or implement tools differently. Check your use case on the deployed artifact; a valid file or Ollama import is not a quality, tool-calling, performance, or numerical-parity result. Unsupported converter/model combinations can still use the original adapter ZIP. Ollama registration verifies the blob, not that its effective chat template, stop conditions or generation match the training runtime.
- Exporting isn't publishing. Check the original base model license and any data-sharing restrictions before distributing an artifact. The local controller does not push to a registry.
