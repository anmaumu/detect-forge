from __future__ import annotations
import csv, hashlib, json, random, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .config import AppConfig

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def images(folder: Path) -> list[Path]:
    return [] if not folder.exists() else sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)

def read_image(path: Path) -> np.ndarray:
    value = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if value is None: raise ValueError(f"Could not read image: {path}")
    return value

def read_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    value = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if value is None: raise ValueError(f"Could not read mask: {path}")
    if (value.shape[1], value.shape[0]) != size: value = cv2.resize(value, size, interpolation=cv2.INTER_NEAREST)
    return np.where(value > 127, 255, 0).astype(np.uint8)

def save(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), value): raise OSError(f"Could not write: {path}")

def initialize(root: Path, name: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for folder in ("data/anomaly", "data/anomaly_masks", "data/normal", "data/generation_masks", "work/lora_dataset", "models", "outputs"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    target = root / "config.yaml"
    if not target.exists():
        target.write_text(CONFIG.format(name=name or root.name), encoding="utf-8")
    return target

CONFIG = """project:\n  name: {name}\n  seed: 42\ndataset:\n  anomaly_dir: data/anomaly\n  anomaly_mask_dir: data/anomaly_masks\n  normal_dir: data/normal\n  generation_mask_dir: data/generation_masks\ndefect:\n  name: defect\n  trigger: zxq defect\n  prompt: a small realistic localized zxq defect, consistent material texture and illumination\n  negative_prompt: structural deformation, changed background, text, watermark\npreparation:\n  resolution: 768\n  copies_per_image: 5\n  crop_expansion_min: 2.0\n  crop_expansion_max: 4.0\ntraining:\n  backend: mock\n  base_model: stabilityai/stable-diffusion-xl-base-1.0\n  output_dir: models/defect_lora\n  diffusers_script: external/diffusers/examples/dreambooth/train_dreambooth_lora_sdxl.py\n  rank: 16\n  learning_rate: 0.0001\n  max_steps: 600\n  mixed_precision: fp16\ngeneration:\n  backend: mock\n  model: diffusers/stable-diffusion-xl-1.0-inpainting-0.1\n  output_dir: outputs/generated\n  samples_per_image: 3\n  strength: 0.72\n  guidance_scale: 5.5\n  lora_scale: 0.8\n  steps: 35\n"""

def prepare(cfg: AppConfig) -> int:
    source, masks, output = cfg.path(cfg.dataset.anomaly_dir), cfg.path(cfg.dataset.anomaly_mask_dir), cfg.root / "work/lora_dataset"
    output.mkdir(parents=True, exist_ok=True)
    rng, records, count = random.Random(cfg.seed), [], 0
    for path in images(source):
        image = read_image(path); mask_path = masks / f"{path.stem}.png"
        if not mask_path.exists(): continue
        mask = read_mask(mask_path, (image.shape[1], image.shape[0])); ys, xs = np.where(mask > 0)
        if len(xs) == 0: continue
        for copy in range(cfg.preparation.copies_per_image):
            scale = rng.uniform(cfg.preparation.crop_expansion_min, cfg.preparation.crop_expansion_max)
            cx, cy = (xs.min()+xs.max())/2, (ys.min()+ys.max())/2
            side = max(64, int(max(xs.max()-xs.min()+1, ys.max()-ys.min()+1)*scale))
            x1, y1 = max(0, int(cx-side/2)), max(0, int(cy-side/2)); x2, y2 = min(image.shape[1], x1+side), min(image.shape[0], y1+side)
            crop = cv2.resize(image[y1:y2, x1:x2], (cfg.preparation.resolution,)*2, interpolation=cv2.INTER_AREA)
            if copy and rng.random() < .5: crop = cv2.flip(crop, 1)
            if copy: crop = np.clip(crop.astype(np.float32)*rng.uniform(.92,1.08)+rng.uniform(-6,6),0,255).astype(np.uint8)
            filename=f"{count:06d}.png"; save(output/filename,crop)
            records.append({"file_name":filename,"text":f"a close-up industrial surface with {cfg.trigger}","source_image":path.name}); count += 1
    with (output/"metadata.jsonl").open("w",encoding="utf-8") as f:
        for record in records: f.write(json.dumps(record,ensure_ascii=False)+"\n")
    return count

def train(cfg: AppConfig) -> Path:
    output=cfg.path(cfg.training.output_dir); output.mkdir(parents=True,exist_ok=True)
    if cfg.training.backend == "mock":
        artifact=output/"mock_lora.json"; artifact.write_text(json.dumps({"backend":"mock","trigger":cfg.trigger,"seed":cfg.seed},indent=2),encoding="utf-8"); return artifact
    script=cfg.path(cfg.training.diffusers_script)
    if not script.exists(): raise FileNotFoundError(f"Diffusers training script not found: {script}")
    command=["accelerate","launch",str(script),f"--pretrained_model_name_or_path={cfg.training.base_model}",f"--instance_data_dir={cfg.root/'work/lora_dataset'}",f"--output_dir={output}",f"--instance_prompt=a close-up industrial surface with {cfg.trigger}",f"--resolution={cfg.preparation.resolution}","--train_batch_size=1","--gradient_accumulation_steps=4","--gradient_checkpointing",f"--learning_rate={cfg.training.learning_rate}","--lr_scheduler=constant","--lr_warmup_steps=0",f"--rank={cfg.training.rank}",f"--max_train_steps={cfg.training.max_steps}","--checkpointing_steps=100",f"--mixed_precision={cfg.training.mixed_precision}",f"--seed={cfg.seed}"]
    subprocess.run(command,cwd=cfg.root,check=True); return output

def _seed(name: str, index: int, base: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{name}:{index}:{base}".encode()).digest()[:4],"little")

def _mock_generate(image: np.ndarray, mask: np.ndarray, seed: int, strength: float) -> np.ndarray:
    rng=np.random.default_rng(seed); texture=rng.normal(0,35*strength,image.shape).astype(np.float32)
    dark=image.astype(np.float32)*(1-.45*strength)+texture
    alpha=cv2.GaussianBlur((mask.astype(np.float32)/255),(0,0),1.2)[...,None]
    return np.clip(image*(1-alpha)+dark*alpha,0,255).astype(np.uint8)

def generate(cfg: AppConfig) -> int:
    normals, masks, output=cfg.path(cfg.dataset.normal_dir),cfg.path(cfg.dataset.generation_mask_dir),cfg.path(cfg.generation.output_dir)
    image_out, mask_out=output/"images",output/"masks"; image_out.mkdir(parents=True,exist_ok=True); mask_out.mkdir(parents=True,exist_ok=True)
    pipe=None
    if cfg.generation.backend == "diffusers":
        import torch
        from diffusers import AutoPipelineForInpainting
        pipe=AutoPipelineForInpainting.from_pretrained(cfg.generation.model,torch_dtype=torch.float16,variant="fp16",use_safetensors=True)
        pipe.load_lora_weights(str(cfg.path(cfg.training.output_dir))); pipe.enable_model_cpu_offload(); pipe.enable_vae_slicing(); pipe.enable_vae_tiling()
    records=[]
    for path in images(normals):
        image=read_image(path); mask_path=masks/f"{path.stem}.png"
        if not mask_path.exists(): continue
        mask=read_mask(mask_path,(image.shape[1],image.shape[0]))
        if not np.any(mask): continue
        for index in range(cfg.generation.samples_per_image):
            seed=_seed(path.name,index,cfg.seed)
            if pipe is None: result=_mock_generate(image,mask,seed,cfg.generation.strength)
            else:
                import torch
                rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)); pil_mask=Image.fromarray(mask)
                result_pil=pipe(prompt=cfg.prompt,negative_prompt=cfg.negative_prompt,image=rgb,mask_image=pil_mask,strength=cfg.generation.strength,guidance_scale=cfg.generation.guidance_scale,num_inference_steps=cfg.generation.steps,generator=torch.Generator("cpu").manual_seed(seed),cross_attention_kwargs={"scale":cfg.generation.lora_scale}).images[0]
                result=cv2.cvtColor(np.asarray(result_pil),cv2.COLOR_RGB2BGR)
            name=f"{path.stem}__sample_{index:03d}.png"; save(image_out/name,result); save(mask_out/name,mask)
            records.append({"generated_image":name,"normal_image":path.name,"mask":mask_path.name,"seed":seed,"backend":cfg.generation.backend,
                "base_model":cfg.generation.model if cfg.generation.backend=="diffusers" else None,
                "model_license":"CreativeML Open RAIL++-M" if cfg.generation.backend=="diffusers" else None,
                "license_notice":"The operator is responsible for complying with the base model license and for rights in input images and outputs."})
    (output/"metadata.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8"); return len(records)

def validate(cfg: AppConfig) -> tuple[int, Path]:
    output=cfg.path(cfg.generation.output_dir); metadata=json.loads((output/"metadata.json").read_text(encoding="utf-8")); rows=[]
    for item in metadata:
        original=read_image(cfg.path(cfg.dataset.normal_dir)/item["normal_image"]); generated=read_image(output/"images"/item["generated_image"]); mask=read_mask(output/"masks"/item["generated_image"],(original.shape[1],original.shape[0]))
        diff=np.abs(original.astype(np.float32)-generated.astype(np.float32)); inside=mask>0; outside=~inside
        inside_mae=float(diff[inside].mean()) if inside.any() else 0.; outside_mae=float(diff[outside].mean()) if outside.any() else 0.
        status="accepted" if inside_mae>=2 and outside_mae<=5 else ("no_defect" if inside_mae<2 else "outside_changed")
        rows.append({"image":item["generated_image"],"inside_mae":round(inside_mae,4),"outside_mae":round(outside_mae,4),"status":status})
    report=output/"validation.csv"
    with report.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["image","inside_mae","outside_mae","status"]); writer.writeheader(); writer.writerows(rows)
    return len(rows),report
