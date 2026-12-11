import argparse
from pathlib import Path

import torch
from _workflow_config import PROJECT_ROOT, parse_workflow_args

from generate_route import sample_route, visualize_generated_route
from model_training.model_utils import build_model_from_checkpoint

_DEFAULT_DB   = PROJECT_ROOT / "data" / "raw" / "kilter_database.sqlite"
_DEFAULT_CKPT = PROJECT_ROOT / "data" / "models" / "gen_model.pt"
_IMAGES_ROOT  = PROJECT_ROOT / "data" / "raw" / "kilter_images"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a route by sampling from the VAE latent space.")
    parser.add_argument("--checkpoint-path", default=str(_DEFAULT_CKPT))
    parser.add_argument("--db-path",         default=str(_DEFAULT_DB))
    parser.add_argument("--n-holds",  type=int, default=15,
                        help="Number of holds to generate (default 15).")
    parser.add_argument("--seed",     type=int, default=None,
                        help="Random seed for reproducibility.")
    parser.add_argument("--output-path", default=None,
                        help="Save figure to this path instead of showing it.")
    args = parse_workflow_args(parser, "generate")

    device = torch.device("cpu")
    print(f"Loading checkpoint: {args.checkpoint_path}")
    model, _ = build_model_from_checkpoint(args.checkpoint_path, vocabs=None, device=device)
    model.eval()

    ckpt   = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    vocabs = ckpt["vocabs"]

    print(f"Sampling route with n_holds={args.n_holds}, seed={args.seed}")
    holds = sample_route(model, vocabs, n_holds=args.n_holds, device=device, seed=args.seed)
    print(f"Valid holds after EOS filtering: {len(holds)}")
    for h in holds:
        print(f"  hole_id={h['hole_id']:5d}  role_id={h['role_id']:<4}  type={h['type_name']}")

    visualize_generated_route(
        holds,
        db_path=Path(args.db_path),
        images_root=_IMAGES_ROOT,
        title=f"Generated Route  n_holds={args.n_holds}  seed={args.seed}",
        output_path=Path(args.output_path) if args.output_path else None,
    )


if __name__ == "__main__":
    main()
