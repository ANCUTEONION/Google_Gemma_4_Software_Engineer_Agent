"""Python extraction of notebook cell 08; see parent README for required runtime globals."""
import litellm
import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters, validate_directory
from adk_submission.schema import SandboxedAgentConfig
from adk_submission.yaml_loader import load_yaml
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, build_submission_limits

litellm.drop_params = True

TARGET_MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH = MODEL_DIR
INFERENCE_API_KEY = 'EMPTY'

# Validate the submission directory with the current adk-submission API, then
# read the root model declaration without relying on the removed
# swegemma.models.validate_single_declared_model helper.
submission_limits, _ = build_submission_limits()
submission_layout = validate_directory(AGENT_DIR, limits=submission_limits)
root_config_data = load_yaml(
    submission_layout.config_path,
    submission_layout.root_dir,
    limits=submission_limits,
)
SandboxedAgentConfig.model_validate(root_config_data)
declared_model = root_config_data.get('model')
if declared_model != TARGET_MODEL_NAME:
    raise ValueError(
        f'Expected model {TARGET_MODEL_NAME!r}, got {declared_model!r}'
    )
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)

gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)

vllm_cfg = VllmConfig(
    model=str(MODEL_PATH),
    port=8000,
    host='127.0.0.1',
    tool_call_parser='gemma4',
    reasoning_parser='gemma4',
    max_model_len=32768,
    dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
    gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True,
    enable_lora=True,
    max_loras=8,
    max_lora_rank=128,
    tensor_parallel_size=tp_size,
    startup_timeout=60 * 20,
)
server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
server_instance.start()
print(f'vLLM server started on {server_instance.base_url} (tp={tp_size})')

# Register model and LoRA adapter aliases for Google ADK
models = server_instance.create_model_registry(
    aliases=[declared_model, TARGET_MODEL_NAME],
    model_prefix='openai/',
    api_key=INFERENCE_API_KEY,
)