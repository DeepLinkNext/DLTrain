import json
import os
import sys
from pathlib import Path

model_path = os.environ.get("MODEL_PATH", "/mnt/afs-a3-weight-share/Intern-S2-Preview")

import torch
from transformers.utils.import_utils import is_flash_linear_attention_available

print("HF_FLA_BEFORE_ADAPTOR:",
      is_flash_linear_attention_available(), flush=True)
from transformers import Qwen3NextForCausalLM
import transformers
from transformers.dynamic_module_utils import get_class_from_dynamic_module

InternS2HF = get_class_from_dynamic_module(
    "modeling_interns2_preview.InternS2PreviewForConditionalGeneration",
    model_path,
    local_files_only=True,
)
transformers.InternS2PreviewForConditionalGeneration = InternS2HF
print("HF_CLASS_REGISTERED:", InternS2HF.__module__, flush=True)

import megatron_adaptor

workdir = Path(os.environ["WORKDIR"])
sys.path.insert(0, str(workdir / "src/DLTrain-Bridge/src"))

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import Qwen35VLMoEBridge
from megatron.bridge.models.qwen_vl.qwen35_vl_provider import Qwen35VLMoEModelProvider


class InternS2PreviewProvider(Qwen35VLMoEModelProvider):
    def _build_decoder_spec(self, vp_stage):
        from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
            get_transformer_block_with_experimental_attention_variant_spec,
        )
        from megatron.core.ssm import gated_delta_net

        if not gated_delta_net.HAVE_FLA:
            # Bind DLTrain's Ascend fallbacks if Megatron imported GDN before the adaptor.
            from megatron_adaptor.patches.megatron.gdn_packed_seq import (
                _npu_causal_conv1d,
                _npu_chunk_gated_delta_rule,
                _npu_l2norm,
            )

            gated_delta_net.causal_conv1d = _npu_causal_conv1d
            gated_delta_net.chunk_gated_delta_rule = _npu_chunk_gated_delta_rule
            gated_delta_net.l2norm = _npu_l2norm
            gated_delta_net.HAVE_FLA = True

        return get_transformer_block_with_experimental_attention_variant_spec(self, vp_stage=vp_stage)


@MegatronModelBridge.register_bridge(
    source=InternS2HF,
    target=Qwen3VLModel,
    provider=InternS2PreviewProvider,
    model_type="intern_s2_preview",
)
class InternS2PreviewBridge(Qwen35VLMoEBridge):
    def provider_bridge(self, hf_pretrained):
        provider = super().provider_bridge(hf_pretrained)
        layer_types = hf_pretrained.config.text_config.layer_types
        if (
            not layer_types
            or len(layer_types) != provider.num_layers
            or set(layer_types) - {"linear_attention", "full_attention"}
        ):
            raise ValueError(f"Invalid Intern-S2 attention layout: {layer_types}")
        provider.linear_attention_freq = [int(kind == "linear_attention") for kind in layer_types]
        return provider

    def build_conversion_tasks(self, hf_pretrained, megatron_model):
        from megatron.core import parallel_state
        from megatron.core.utils import unwrap_model

        tasks = super().build_conversion_tasks(hf_pretrained, megatron_model)
        state_keys = hf_pretrained.state.source.get_all_keys()
        expected = {key for key in state_keys if key.startswith(("model.language_model.", "lm_head."))}
        mapped, covered = set(), set()
        for task in tasks:
            if task is None or task.megatron_module is None or not task.param_name.startswith("language_model."):
                continue
            keys = task.mapping.hf_param
            keys = {keys} if isinstance(keys, str) else set(keys.values())
            if task.param_weight is not None and keys <= expected:
                mapped.update(keys)
                covered.add(id(task.param_weight))

        missing_params = {
            name
            for model in unwrap_model(megatron_model)
            for name, param in model.language_model.named_parameters()
            if id(param) not in covered
        }
        pp_size = parallel_state.get_pipeline_model_parallel_world_size()
        if pp_size > 1:
            gathered = [None] * pp_size
            torch.distributed.all_gather_object(
                gathered, (mapped, missing_params), group=parallel_state.get_pipeline_model_parallel_group()
            )
            mapped = set().union(*(keys for keys, _ in gathered))
            missing_params = set().union(*(names for _, names in gathered))
        missing_keys = expected - mapped
        if missing_keys or missing_params:
            raise ValueError(
                f"Incomplete Intern-S2 language weight mapping. HF: {sorted(missing_keys)[:12]}. "
                f"Megatron: {sorted(missing_params)[:12]}"
            )
        return tasks


from transformers import AutoConfig
from megatron.bridge.models.conversion import auto_bridge as ab_module

hf_config = AutoConfig.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
)
lookup_key = ab_module.get_causal_lm_class_name_via_auto_map(
    config=hf_config,
)
assert lookup_key == "InternS2PreviewForCausalLM", repr(lookup_key)

@MegatronModelBridge.register_bridge(
    source=lookup_key,
    target=Qwen3VLModel,
    provider=InternS2PreviewProvider,
    model_type="intern_s2_preview",
)
class InternS2PreviewCausalBridge(InternS2PreviewBridge):
    pass

print("BRIDGE_LOOKUP_KEY:", lookup_key, flush=True)

bridge = AutoBridge.from_hf_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
)
provider = bridge.to_megatron_provider(load_weights=True)

settings = {
    "tensor_model_parallel_size": 2,
    "pipeline_model_parallel_size": 1,
    "expert_model_parallel_size": 8,
    "expert_tensor_parallel_size": 2,
    "context_parallel_size": 1,
    "sequence_parallel": True,
    "params_dtype": torch.bfloat16,
    "pipeline_dtype": torch.bfloat16,
    "bf16": True,
    "fp16": False,
    "seq_length": 128,
    "language_max_sequence_length": 128,
    "kv_channels": 256,
    "mtp_num_layers": 0,
    "freeze_vision_model": True,
    "freeze_vision_projection": True,
    "moe_permute_fusion": False,
    "gradient_accumulation_fusion": False,
}
for name, value in settings.items():
    setattr(provider, name, value)

expected = {
    "num_layers": 40,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_query_groups": 2,
    "num_moe_experts": 256,
    "moe_router_topk": 8,
}
for name, value in expected.items():
    actual = getattr(provider, name)
    assert actual == value, (name, actual, value)

provider.finalize()
fields = list(expected) + list(settings) + [
    "experimental_attention_variant", "linear_attention_freq",
    "moe_ffn_hidden_size",
]
summary = {name: getattr(provider, name, None) for name in fields}
text = json.dumps(summary, indent=2, default=str)
print(text, flush=True)
(workdir / "logs").mkdir(parents=True, exist_ok=True)
(workdir / "logs/interns2-provider.json").write_text(
    text + "\n", encoding="utf-8",
)
print("INTERNS2_PROVIDER_CONFIG_OK", flush=True)
