from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from threading import Lock


BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
MODEL_REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
SELECTED_ADAPTER_HASH = "55c67d087a566b3224554c6fbe4567512bdb019ac3521c863490fb92e4540d83"
SYSTEM_MESSAGE = (
    "You write SQLite queries. Return exactly one read-only SQL query and nothing else. "
    "Use only the supplied database schema. Do not use Markdown or explanations."
)


def messages_for(question, schema):
    user = f"Schema:\n{schema}\n\nEvidence:\n\n\nQuestion:\n{question}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


class ModelService:
    def __init__(self, adapter_path, load_in_4bit=True, device="auto"):
        self.adapter_path = Path(adapter_path)
        self.load_in_4bit = load_in_4bit
        self.device_setting = device
        self.model = None
        self.tokenizer = None
        self.adapter_loaded = False
        self.lock = Lock()

    def validate_adapter(self):
        config_path = self.adapter_path / "adapter_config.json"
        weight_path = self.adapter_path / "adapter_model.safetensors"
        if not config_path.is_file() or not weight_path.is_file():
            raise FileNotFoundError(
                f"Put adapter_config.json and adapter_model.safetensors in {self.adapter_path}."
            )
        config = json.loads(config_path.read_text())
        if config.get("base_model_name_or_path") != BASE_MODEL:
            raise ValueError("This app requires the selected Qwen2.5-Coder-3B-Instruct adapter.")
        if config.get("revision") not in (None, MODEL_REVISION):
            raise ValueError("The adapter configuration specifies a different base-model revision.")
        digest = hashlib.sha256()
        with weight_path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != SELECTED_ADAPTER_HASH:
            raise ValueError("Adapter weights differ from the selected capstone adapter.")

    def load(self, model_choice):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        if model_choice == "lora" and not self.adapter_loaded:
            self.validate_adapter()
        if self.model is None:
            if self.device_setting not in {"auto", "cuda", "cpu"}:
                raise ValueError("MODEL_DEVICE must be auto, cuda, or cpu.")
            use_cuda = self.device_setting != "cpu" and torch.cuda.is_available()
            if self.device_setting == "cuda" and not use_cuda:
                raise ValueError("MODEL_DEVICE=cuda, but CUDA is unavailable.")
            if self.load_in_4bit and not use_cuda:
                raise ValueError(
                    "4-bit inference requires CUDA in this app. Use a supported GPU, "
                    "or set LOAD_IN_4BIT=false and MODEL_DEVICE=cpu for slower CPU inference."
                )
            self.device = "cuda:0" if use_cuda else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=MODEL_REVISION)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            options = {
                "revision": MODEL_REVISION,
                "device_map": {"": 0 if use_cuda else "cpu"},
                "torch_dtype": torch.float16 if use_cuda else torch.float32,
            }
            if self.load_in_4bit:
                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
                )
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **options)
            model.eval()
            model.config.use_cache = True
            self.model, self.tokenizer = model, tokenizer
        if model_choice == "lora" and not self.adapter_loaded:
            from peft import PeftModel

            try:
                self.model = PeftModel.from_pretrained(
                    self.model, str(self.adapter_path), is_trainable=False
                )
            except Exception:
                self.model = None
                self.tokenizer = None
                raise
            self.model.eval()
            self.model.config.use_cache = True
            self.adapter_loaded = True

    def generate(self, question, schema, model_choice):
        import torch

        if model_choice not in {"base", "lora"}:
            raise ValueError("Unknown model selection.")
        with self.lock:
            self.load(model_choice)
            prompt = self.tokenizer.apply_chat_template(
                messages_for(question, schema), tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            length = inputs.input_ids.shape[1]
            if length > 4096:
                raise ValueError(
                    f"Schema and question require {length} input tokens; limit is 4096. "
                    "Try BM25 schema retrieval. No input was silently truncated."
                )
            inputs = inputs.to(self.device)
            adapter_context = (
                self.model.disable_adapter()
                if model_choice == "base" and self.adapter_loaded else nullcontext()
            )
            with adapter_context, torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=512, do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new_tokens = output[0, length:]
            return {
                "raw_response": self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                "input_tokens": length, "output_tokens": len(new_tokens),
                "hit_output_limit": len(new_tokens) == 512,
            }
