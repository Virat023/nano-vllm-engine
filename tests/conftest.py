import sys
import types

# Prevent nanovllm/__init__.py from importing ModelRunner/triton/flash_attn on CPU-only Windows
if "nanovllm.llm" not in sys.modules:
    stub_llm = types.ModuleType("nanovllm.llm")
    stub_llm.LLM = object
    sys.modules["nanovllm.llm"] = stub_llm
