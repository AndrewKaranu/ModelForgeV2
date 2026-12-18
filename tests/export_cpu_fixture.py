"""Make and inspect deterministic tiny Llama/Qwen checkpoints with real CPU ML libraries.

Invoked only by test_export_runtime_cpu in a separate, explicitly supplied runtime.
All model/tokenizer weights are synthetic and written to the test's temporary directory.
"""

import json
import os
import sys
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config, PreTrainedTokenizerFast


def _common(model_type):
    return dict(
        vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=model_type == "llama",
    )


def make(root, family, repo, revision, template, precision):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    torch.manual_seed(1923)
    base = root / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    adapter = root / "adapter"
    base.mkdir(parents=True)
    config = (LlamaConfig(**_common(family)) if family == "llama"
              else Qwen3Config(head_dim=8, **_common(family)))
    model = AutoModelForCausalLM.from_config(config).to(dtype)
    model.save_pretrained(base)
    tokenizer = Tokenizer(WordLevel(
        {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "Check": 4, ".": 5}, unk_token="<unk>",
    ))
    tokenizer.pre_tokenizer = Whitespace()
    wrapper = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
        chat_template=template,
    )
    wrapper.save_pretrained(base)
    peft = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        # Nonzero adapter; check the test can distinguish a no-op merge.
        for name, tensor in peft.named_parameters():
            if ".lora_" in name:
                tensor.copy_(torch.randn_like(tensor) * 0.18)
    peft.save_pretrained(adapter)
    wrapper.save_pretrained(adapter)
    config_file = adapter / "adapter_config.json"
    config_data = json.loads(config_file.read_bytes())
    config_data.update(base_model_name_or_path=repo, revision=revision)
    config_file.write_text(json.dumps(config_data))


def compare(root, repo, revision, precision):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    base_path = root / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    options = dict(dtype=dtype, local_files_only=True, trust_remote_code=False,
                   use_safetensors=True, device_map="cpu", attn_implementation="eager")
    model = AutoModelForCausalLM.from_pretrained(base_path, **options)
    ids = torch.tensor([[1, 4, 5, 2]])
    with torch.inference_mode():
        base = model.eval()(input_ids=ids).logits.float()
        reference = PeftModel.from_pretrained(model, root / "adapter", strict_adapter_check="error").eval()
        expected = reference(input_ids=ids).logits.float()
        merged = AutoModelForCausalLM.from_pretrained(root / "merged", **options).eval()
        actual = merged(input_ids=ids).logits.float()
    if torch.max(abs(base - expected)).item() < 0.005:
        raise AssertionError("Fixture failed to distinguish the adapter from the untouched base.")
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.025)


def damage(path):
    # Still a valid dense Safetensors file, but lacks a required projection tensor.
    tensors = load_file(path)
    del tensors[next(name for name in tensors if name.endswith("q_proj.weight"))]
    save_file(tensors, path, metadata={"format": "pt"})


def drift(path):
    tensors = load_file(path)
    generator = torch.Generator().manual_seed(139)
    for name, tensor in tensors.items():
        if name.endswith(("embed_tokens.weight", "lm_head.weight")):
            tensors[name] = (torch.randn(tensor.shape, generator=generator) * 16).to(tensor.dtype)
    save_file(tensors, path, metadata={"format": "pt"})


def retype(path):
    tensors = load_file(path)
    dtype = next(iter(tensors.values())).dtype
    alternate = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
    save_file({name: weight.to(alternate) for name, weight in tensors.items()}, path, metadata={"format": "pt"})


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode, folder, *args = sys.argv[1:]
    assert os.environ.get("HF_HUB_OFFLINE") == "1" and not torch.cuda.is_available()
    {"make": make, "compare": compare, "damage": damage, "drift": drift, "retype": retype}[mode](Path(folder), *args)
