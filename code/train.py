"""Train the shared-stem adapter from aligned image triplets."""
from pathlib import Path
import argparse, csv, os, random, runpy, sys
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]


def check(dataset):
    with (dataset / "pairs.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {r["id"] for r in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError("Expected unique sample identifiers in pairs.csv")
    for folder in ("path", "flower", "target"):
        if {p.stem for p in (dataset / "train" / folder).glob("*.png")} != keys:
            raise ValueError(f"Check file names in train/{folder} against pairs.csv")
    for r in rows:
        key = r["id"]
        size = (1024, 352 if r["prototype"] == "SW1-C" else 416)
        for name in ("path", "flower", "target"):
            src = dataset / "train" / name / (key + ".png")
            with Image.open(src) as im:
                if im.size != size:
                    raise ValueError(f"Check dimensions: {src}")
                im.verify()
        if not (dataset / "train" / "target" / (key + ".txt")).read_text(encoding="utf8").strip():
            raise ValueError(f"Missing prompt for {key}")
        if r["edit"] != "base" and r["parent_id"] not in keys:
            raise ValueError(f"Unknown edit source for {key}")
    print(f"Found {len(rows)} aligned training triplets.")


def configuration(dataset, base, out):
    conf = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf8"))
    proc = conf["config"]["process"][0]
    ds = proc["datasets"][0]
    ds["folder_path"] = str(dataset / "train" / "target")
    ds["control_path"] = [str(dataset / "train" / s) for s in ("path", "flower")]
    proc["model"]["name_or_path"] = str(base)
    proc["training_folder"] = str(out)
    return conf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--base", type=Path)
    p.add_argument("--toolkit", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/training"))
    p.add_argument(
        "--check", action="store_true", help="Check only. Does not open a GPU or start training."
    )
    args = p.parse_args()
    data = args.data.resolve()
    check(data)
    if args.check:
        return
    if args.base is None or args.toolkit is None:
        p.error("Specify --toolkit and --base.")
    toolkit = args.toolkit.resolve()
    base = args.base.resolve()
    if not (toolkit / "run.py").is_file() or not base.is_dir():
        p.error("Check the AI Toolkit directory and local 4B Base directory.")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error("Choose a new output folder for training.")
    out.mkdir(parents=True, exist_ok=True)
    config = configuration(data, base, out)
    ready = out / "train.yaml"
    ready.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    import numpy as np
    import torch

    os.environ["SEED"] = "42"
    os.environ.setdefault("WANDB_DISABLED", "true")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    sys.path.insert(0, str(toolkit))
    import toolkit.dataloader_mixins as mixins

    mixins.TEXT_EMBED_CACHE_BATCH = 1
    os.chdir(toolkit)
    sys.argv = [str(toolkit / "run.py"), str(ready)]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
