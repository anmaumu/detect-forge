from __future__ import annotations
import argparse
from pathlib import Path
from .annotation import annotate
from .config import load_config
from .core import generate, initialize, prepare, train, validate

def parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(prog="defect-forge",description="Few-shot visual defect data generator")
    sub=p.add_subparsers(dest="command",required=True)
    init=sub.add_parser("init"); init.add_argument("directory",type=Path); init.add_argument("--name")
    for name in ("prepare","train","generate","validate"):
        cmd=sub.add_parser(name); cmd.add_argument("--config",type=Path,default=Path("config.yaml"))
    ann=sub.add_parser("annotate"); ann.add_argument("kind",choices=("anomaly","generation")); ann.add_argument("--config",type=Path,default=Path("config.yaml")); ann.add_argument("--brush",type=int,default=12)
    run=sub.add_parser("run"); run.add_argument("--config",type=Path,default=Path("config.yaml"))
    return p

def main(argv: list[str] | None = None) -> int:
    args=parser().parse_args(argv)
    if args.command=="init": print(f"Created: {initialize(args.directory,args.name)}"); return 0
    cfg=load_config(args.config)
    if args.command=="annotate":
        source=cfg.dataset.anomaly_dir if args.kind=="anomaly" else cfg.dataset.normal_dir
        target=cfg.dataset.anomaly_mask_dir if args.kind=="anomaly" else cfg.dataset.generation_mask_dir
        print(f"Saved {annotate(cfg.path(source),cfg.path(target),args.brush)} masks"); return 0
    if args.command=="prepare": print(f"Prepared {prepare(cfg)} images"); return 0
    if args.command=="train": print(f"Model artifact: {train(cfg)}"); return 0
    if args.command=="generate": print(f"Generated {generate(cfg)} images"); return 0
    if args.command=="validate": count,path=validate(cfg); print(f"Validated {count} images: {path}"); return 0
    if args.command=="run":
        print(f"Prepared {prepare(cfg)} images"); print(f"Model artifact: {train(cfg)}"); print(f"Generated {generate(cfg)} images"); count,path=validate(cfg); print(f"Validated {count} images: {path}"); return 0
    return 2

if __name__=="__main__": raise SystemExit(main())

