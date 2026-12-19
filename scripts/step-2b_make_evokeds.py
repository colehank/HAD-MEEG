"""Make participant and group category averages from the shared epochs."""

import argparse

from joblib import dump
from loguru import logger

from src import DataConfig
from src.evo.group import average_by_category


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group-only",
        action="store_true",
        help="Skip individual evoked files when only group RSA is needed.",
    )
    args = parser.parse_args()
    cfg = DataConfig()
    inputs = cfg.derivatives_root / "epochs"
    output = cfg.results_root / "evos"
    grand = output / "grand_evo"
    grand.mkdir(parents=True, exist_ok=True)
    subject_dir = None if args.group_only else output / "sub_evo"
    for modality in cfg.datatypes:
        files = sorted(inputs.glob(f"sub-*_epo_{modality}.fif"))
        if cfg.subjects:
            files = [
                path for path in files if path.stem.split("_")[0][4:] in cfg.subjects
            ]
        if not files:
            raise SystemExit(f"No {modality.upper()} epochs found under {inputs}.")
        logger.info(
            "Averaging {} {} participants by channel name", len(files), modality.upper()
        )
        group = average_by_category(files, subject_dir=subject_dir)
        dump(group, grand / f"grand_evo_{modality}.pkl")
        del group


if __name__ == "__main__":
    main()
