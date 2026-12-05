"""Bring a Colab results zip back into results/ WITHOUT losing the local log.
    python -m scripts.merge_colab_results planA_results.zip

Unzipping straight over the repo would replace results/experiments.csv with
Colab's copy, which only holds the Colab rows. This script instead:
  * copies out-of-fold files, logs and saved fold predictions (ft_partial),
    refusing to overwrite a local file that differs (prints a warning instead);
  * APPENDS Colab's experiment rows that the local log doesn't have yet.
"""
import filecmp
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from src.load import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"


def main(zip_path):
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():  # only accept plain paths inside results/
                if not name.startswith("results/") or ".." in Path(name).parts:
                    raise ValueError(f"unexpected path in zip: {name}")
            z.extractall(tmp)
        src_dir = Path(tmp) / "results"
        copied, same, conflicts = 0, 0, []
        for f in src_dir.rglob("*"):
            if f.is_dir() or f.name == "experiments.csv":
                continue
            dest = RESULTS / f.relative_to(src_dir)
            if dest.exists():
                if filecmp.cmp(f, dest, shallow=False):
                    same += 1
                else:
                    conflicts.append(str(dest.relative_to(PROJECT_ROOT)))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            copied += 1
        print(f"copied {copied} new files, {same} already identical")
        for c in conflicts:
            print(f"  NOT overwritten (local copy differs): {c}")

        colab_log = src_dir / "experiments.csv"
        if colab_log.exists():
            local = pd.read_csv(RESULTS / "experiments.csv")
            new = pd.read_csv(colab_log)
            key = ["timestamp", "experiment"]
            new = new.merge(local[key], on=key, how="left", indicator=True)
            new = new[new["_merge"] == "left_only"].drop(columns="_merge")
            pd.concat([local, new], ignore_index=True).to_csv(RESULTS / "experiments.csv", index=False)
            print(f"appended {len(new)} Colab experiment rows to results/experiments.csv:")
            for _, r in new.iterrows():
                print(f"  {r['experiment']}: F1 {r['f1_mean']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
