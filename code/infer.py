"""Generate a border from a path map and a flower map with shared flower supports."""
from pathlib import Path
import argparse
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def inputs(folder):
    result = []
    for name in ("path.png", "flower.png"):
        with Image.open(folder / name) as f:
            result.append(f.convert("RGB"))
    w, h = result[0].size
    if result[1].size != (w, h) or w != 1024 or h not in (352, 416):
        raise ValueError("Use two co-registered maps at 1024 x 416 or 1024 x 352.")
    return result


def setup(toolkit, base, weight):
    if not (toolkit / "toolkit").is_dir():
        raise FileNotFoundError("Expected the AI Toolkit checkout at --toolkit")
    if not base.is_dir():
        raise FileNotFoundError("Pass the local FLUX.2 [klein] 4B Base folder via --base.")
    sys.path.insert(0, str(toolkit))
    import torch
    from toolkit.config_modules import ModelConfig, NetworkConfig
    from toolkit.lora_special import LoRASpecialNetwork
    from extensions_built_in.diffusion_models.flux2.flux2_klein_model import Flux2Klein4BModel

    device = "cuda:0"
    m_cfg = ModelConfig(
        name_or_path=str(base),
        arch="flux2_klein_4b",
        dtype="bf16",
        quantize=False,
        quantize_te=False,
        low_vram=False,
        model_kwargs={"match_target_res": False},
    )
    model = Flux2Klein4BModel(device=device, model_config=m_cfg, dtype="bf16")
    model.load_model()

    n_cfg = NetworkConfig(type="lora", linear=16, linear_alpha=16, transformer_only=True)
    target = model.get_model_to_train()
    adapter = LoRASpecialNetwork(
        text_encoder=model.text_encoder,
        unet=target,
        lora_dim=n_cfg.linear,
        multiplier=1.0,
        alpha=n_cfg.linear_alpha,
        train_unet=True,
        train_text_encoder=False,
        network_config=n_cfg,
        network_type=n_cfg.type,
        transformer_only=n_cfg.transformer_only,
        is_transformer=model.is_transformer,
        is_flux=model.model_config.is_flux,
        base_model=model,
        target_lin_modules=model.target_lora_modules,
    )
    adapter.force_to(model.device_torch, dtype=torch.float32)
    model.network = adapter
    adapter._update_torch_multiplier()
    adapter.apply_to(model.text_encoder, target, False, True)
    adapter.load_weights(str(weight))
    adapter.multiplier = 1.0
    adapter.eval()
    if not adapter.get_all_modules():
        raise ValueError(f"No LoRA modules attached for {weight}")

    pipe = model.get_generation_pipeline()
    model.transformer.eval()
    model.vae.eval()
    return model, pipe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", type=Path, required=True, help="Folder containing path.png and flower.png"
    )
    p.add_argument("--output", type=Path, default=Path("outputs/border.png"))
    p.add_argument("--base", type=Path)
    p.add_argument("--toolkit", type=Path)
    p.add_argument("--adapter", type=Path, default=ROOT / "model/blue_scroll.safetensors")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--check",
        action="store_true",
        help="Validate maps and LoRA without loading the base model",
    )
    args = p.parse_args()
    maps = inputs(args.input)
    w, h = maps[0].size
    weight = args.adapter.resolve()
    if not weight.is_file():
        p.error("Provide the LoRA with --adapter or place it at model/blue_scroll.safetensors.")
    prompt = (ROOT / "configs/prompt.txt").read_text(encoding="utf8").strip()
    if args.check:
        from safetensors import safe_open

        with safe_open(weight, framework="numpy") as handle:
            keys = handle.keys()
            layers = [k for k in keys if k.endswith(".lora_A.weight")]
            if not layers or any(
                k.replace("lora_A.weight", "lora_B.weight") not in keys
                or handle.get_slice(k).get_shape()[0] != 16
                for k in layers
            ):
                raise ValueError("Expected rank-16 LoRA pairs.")
            print(f"Inputs: {w} x {h}, {len(layers)} adapter layers. No model loaded.")
        return
    if args.base is None or args.toolkit is None:
        p.error("Inference needs --base and --toolkit.")
    if args.output.exists():
        p.error("Choose an unused output path.")
    import torch
    from torchvision.transforms.functional import to_tensor

    model, pipe = setup(args.toolkit.resolve(), args.base.resolve(), weight)
    with torch.inference_mode():
        controls = [
            to_tensor(im).to(device="cuda:0", dtype=torch.bfloat16) * 2.0 - 1.0 for im in maps
        ]
        out = pipe(
            prompt_embeds=model.get_prompt_embeds(prompt).text_embeds,
            negative_prompt_embeds=model.get_prompt_embeds("").text_embeds,
            width=w,
            height=h,
            control_img_list=controls,
            num_inference_steps=50,
            guidance_scale=4.0,
            generator=torch.Generator(device="cuda:0").manual_seed(args.seed),
        ).images[0]
    if out.size != (w, h):
        raise ValueError(f"Unexpected output dimensions: {out.size}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    out.save(args.output, format="PNG")
    print(args.output)


if __name__ == "__main__":
    main()
