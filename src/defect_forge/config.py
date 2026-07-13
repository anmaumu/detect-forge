from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml

@dataclass
class DatasetConfig:
    anomaly_dir: str = "data/anomaly"
    anomaly_mask_dir: str = "data/anomaly_masks"
    normal_dir: str = "data/normal"
    generation_mask_dir: str = "data/generation_masks"

@dataclass
class PreparationConfig:
    resolution: int = 768
    copies_per_image: int = 5
    crop_expansion_min: float = 2.0
    crop_expansion_max: float = 4.0

@dataclass
class TrainingConfig:
    backend: str = "mock"
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    output_dir: str = "models/defect_lora"
    diffusers_script: str = "external/diffusers/examples/dreambooth/train_dreambooth_lora_sdxl.py"
    rank: int = 16
    learning_rate: float = 1e-4
    max_steps: int = 600
    mixed_precision: str = "fp16"

@dataclass
class GenerationConfig:
    backend: str = "mock"
    model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    output_dir: str = "outputs/generated"
    samples_per_image: int = 3
    strength: float = 0.72
    guidance_scale: float = 5.5
    lora_scale: float = 0.8
    steps: int = 35

@dataclass
class AppConfig:
    root: Path
    name: str = "defect_project"
    seed: int = 42
    defect_name: str = "defect"
    trigger: str = "zxq defect"
    prompt: str = "a small realistic localized zxq defect"
    negative_prompt: str = "structural deformation, changed background"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    preparation: PreparationConfig = field(default_factory=PreparationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p

def _make(cls: type, values: dict[str, Any] | None):
    return cls(**{k: v for k, v in (values or {}).items() if k in cls.__dataclass_fields__})

def load_config(path: Path) -> AppConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    project, defect = raw.get("project", {}), raw.get("defect", {})
    cfg = AppConfig(root=path.parent, name=project.get("name", "defect_project"), seed=int(project.get("seed", 42)),
        defect_name=defect.get("name", "defect"), trigger=defect.get("trigger", "zxq defect"),
        prompt=defect.get("prompt", "a small realistic localized zxq defect"),
        negative_prompt=defect.get("negative_prompt", "structural deformation, changed background"),
        dataset=_make(DatasetConfig, raw.get("dataset")), preparation=_make(PreparationConfig, raw.get("preparation")),
        training=_make(TrainingConfig, raw.get("training")), generation=_make(GenerationConfig, raw.get("generation")))
    if cfg.preparation.resolution < 64: raise ValueError("preparation.resolution must be at least 64")
    if cfg.training.backend not in {"mock", "diffusers"}: raise ValueError("training.backend must be mock or diffusers")
    if cfg.generation.backend not in {"mock", "diffusers"}: raise ValueError("generation.backend must be mock or diffusers")
    return cfg
