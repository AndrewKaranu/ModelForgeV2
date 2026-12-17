# Local deployment exports

After a training run succeeds, open **Runs → Model → Deployment exports**.

| Pick | What you get | Use it with |
| --- | --- | --- |
| Download adapter ZIP | Existing small PEFT adapter, tokenizer and provenance. Requires the exact base revision. | PEFT / the locked ModelForge runtime |
| Build Safetensors ZIP | Standalone merged 16-bit weights and tokenizer in `model/`, with training provenance in `modelforge-source.json`. | Transformers and compatible Safetensors loaders |
| Build GGUF | Standalone Q4_K_M text model produced by llama.cpp. | llama.cpp and compatible local runners |
| Import into local Ollama | Builds or reuses the GGUF and registers it on the controller host’s Ollama. The Model tab gives the exact `ollama run` command. | Ollama bound to `127.0.0.1:11434` |

### One-time setup on the controller host

1. Install and configure your [locked Unsloth runtime](../development.md#train-with-unsloth) on Linux/WSL2 with a supported GPU. The exact base revision must already be in its Hugging Face cache. Exports never download a base, install packages, or use tokens. Budget storage for merged weights and, for GGUF, temporary F16 and final quantized GGUF copies. The rough 2 GiB precheck is a floor, not an estimate.
2. For GGUF or Ollama, set up a trusted checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp), install its model-conversion Python requirements in a separate environment, and build `llama-quantize`. Before starting ModelForge, set the absolute paths (examples):
   ```sh
   export MODELFORGE_GGUF_CONVERTER=/opt/llama.cpp/convert_hf_to_gguf.py
   export MODELFORGE_GGUF_PYTHON=/opt/llama-tools/.venv/bin/python
   export MODELFORGE_GGUF_QUANTIZER=/opt/llama.cpp/build/bin/llama-quantize
   ```
   If the converter’s requirements are already installed in the training runtime, `MODELFORGE_GGUF_PYTHON` can be omitted. No compiler or converter is installed or run until you request a build. ModelForge does not accept paths or commands from the browser.
3. For Ollama, run a recent [local Ollama](https://docs.ollama.com/import) on the **same host** as ModelForge. A browser elsewhere, such as on Windows accessing a WSL2 controller, doesn’t change that requirement. No registry push/pull is part of import. The import uses a model name derived from the published training artifact and refuses a name Ollama already reports as existing. Avoid creating that same name concurrently in another client. A model you remove from Ollama can still be imported manually from the downloaded GGUF.

### What is and isn't verified

- The source adapter must pass existing publication and file checks. Unsloth reloads the pinned base offline, loads every saved adapter tensor with strict checks, and merges it. The merged files and cached downloads are checked. GGUF is produced and quantized with an explicitly configured local converter. Successful Ollama import is checked through its local model API.
- Builds continue after the browser closes while the controller runs. Completed exports survive restart. If the controller stops mid-build, restart and retry. The local GPU lock protects training and evaluation from a merge; if busy, wait and retry.
- The merge uses the saved recipe’s quantization and may change numerical behavior. ModelForge exports the training tokenizer and its fixed template arguments, but a runner can override that template or implement tools differently. Check your use case on the deployed artifact; a valid file or Ollama import is not a quality, tool-calling, performance, or numerical-parity result. Unsupported converter/model combinations can still use the original adapter ZIP.
- Exporting isn't publishing. Check the original base model license and any data-sharing restrictions before distributing an artifact. The local controller does not push to a registry.
