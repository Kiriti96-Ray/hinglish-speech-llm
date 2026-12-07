"""Configuration dataclasses and YAML loader for SwitchHyper-Ultravox."""

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, List, Optional


class ArchMode(str, Enum):
    """Supported adaptation architectures sharing the same evaluation harness."""

    ZERO_SHOT = "zero_shot"
    STATIC_LORA = "static_lora"
    UTTERANCE_ZIPPER = "utterance_zipper"
    SWITCH_HYPER = "switch_hyper"


@dataclass
class SwitchHyperConfig:
    """Full configuration for model adaptation, data streaming, and training."""

    experiment_name: str = "switch_hyper_hinglish"
    model_id: str = "fixie-ai/ultravox-v0_5-llama-3_2-1b"
    audio_encoder_id: Optional[str] = None
    llm_id: Optional[str] = None
    stack_factor: int = 8
    train_projector: bool = False
    projector_lr_mult: float = 2.0
    resume_from: Optional[str] = None
    arch_mode: str = ArchMode.SWITCH_HYPER.value
    dtype: str = "bfloat16"
    device: str = "auto"

    # LoRA & custom architecture hyperparameters
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "o_proj"])
    accent_rank: int = 2
    early_whisper_layer: int = 6
    hyper_hidden_dim: int = 128
    router_temperature: float = 1.0

    # Auxiliary losses
    ortho_loss_weight: float = 0.05
    route_loss_weight: float = 0.15
    balance_loss_weight: float = 0.02

    # Dataset settings
    train_dataset: str = "dianavdavidson/MUCS-Hinglish"
    train_split: str = "train"
    extra_train_dataset: Optional[str] = None
    extra_train_samples: int = 0
    eval_dataset: str = "dianavdavidson/MUCS-Hinglish"
    eval_split: str = "test"
    ood_eval_dataset: Optional[str] = None
    max_train_samples: int = 400
    max_eval_samples: int = 80
    max_audio_seconds: float = 12.0
    streaming: bool = True
    shuffle_buffer: int = 1000
    tasks: List[str] = field(default_factory=lambda: ["mixed_asr", "roman_asr", "en_translate"])

    # Training settings
    batch_size: int = 1
    grad_accum_steps: int = 8
    num_epochs: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    log_every: int = 10
    eval_every: int = 100
    output_dir: str = "runs/switch_hyper"
    tensorboard: bool = True
    tensorboard_dir: Optional[str] = None
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SwitchHyperConfig":
        """Load configuration from a YAML file, merging with defaults."""
        import yaml  # local import keeps lightweight tools fast

        with open(path, "r", encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        valid_fields = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration as a plain dictionary."""
        return asdict(self)
