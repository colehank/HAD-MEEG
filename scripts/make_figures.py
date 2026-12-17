"""Generate HAD-MEEG manuscript figures and their panels."""

import argparse
import shutil
from pathlib import Path

from pydantic import ValidationError

from src.config import PROJECT_ROOT
from src.viz.paper_figures.build import FIGURES, make_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=FIGURES,
        default=FIGURES,
        help="Render only these figures. The default renders all eight and all_figs.pdf.",
    )
    parser.add_argument("--bids-root", type=Path, help="Override MEEG_BIDS_ROOT.")
    parser.add_argument(
        "--derivatives-root",
        type=Path,
        help="Override the derivatives input directory.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results" / "figs"
    )
    parser.add_argument(
        "--quality-data-dir",
        type=Path,
        help="Override the compact plotting tables for Figures 6 and 7; defaults to the bundled paper inputs.",
    )
    args = parser.parse_args()
    if shutil.which("rsvg-convert") is None:
        parser.error("Install librsvg and ensure rsvg-convert is on PATH.")
    bids_root = args.bids_root.resolve() if args.bids_root else None
    derivatives_root = (
        args.derivatives_root.resolve() if args.derivatives_root else None
    )
    try:
        combined = make_figures(
            args.output_dir,
            bids_root=bids_root,
            derivatives_root=derivatives_root,
            figures=args.figures,
            quality_data_dir=args.quality_data_dir,
        )
    except ValidationError as error:
        details = "\n".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        parser.error(f"Check MEEG_BIDS_ROOT in .env or pass --bids-root.\n{details}")
    except FileNotFoundError as error:
        parser.error(str(error))
    print(f"Saved the paper figures to {args.output_dir.resolve()}.")
    if combined is not None:
        print(f"Combined PDF: {combined}")


if __name__ == "__main__":
    main()
