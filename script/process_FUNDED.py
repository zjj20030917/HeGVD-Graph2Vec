import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from baseline.AMPLE.build import build_AMPLE
from baseline.Devign.build import build_Devign
from baseline.FUNDED.build import build_FUNDED
from baseline.IVDetect.build import build_IVDetect
from baseline.ReGVD.build import build_ReGVD
from baseline.ReVeal.build import build_ReVeal
from baseline.VDHGAN.build import build_VDHGAN
from util.path_util import get_Dataset_dir


def process_cwe_type_directory(funded_dir: Path, cwe_type: str) -> Path:
    """Convert FUNDED C/<CWE>/good|bad txt files to a unified csv."""
    cwe_dir = funded_dir / "C" / cwe_type
    target_dir = funded_dir / f"C-{cwe_type}"
    target_dir.mkdir(parents=True, exist_ok=True)

    cwe_csv_path = target_dir / f"{cwe_type}.csv"
    if cwe_csv_path.exists():
        return cwe_csv_path

    good_dir = cwe_dir / "good"
    bad_dir = cwe_dir / "bad"
    if not good_dir.exists() or not bad_dir.exists():
        raise FileNotFoundError(f"Missing good/bad folder under: {cwe_dir}")

    file_path_list = [good_dir / x for x in os.listdir(good_dir)] + [bad_dir / x for x in os.listdir(bad_dir)]

    rows = []
    for index in tqdm(range(len(file_path_list)), desc=f"processing {cwe_type}"):
        file_path = file_path_list[index]
        codes = ""
        label = None
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                stripped = line.strip()
                if stripped in {"0", "1"}:
                    label = int(stripped)
                    break
                codes += line
        if label is None:
            continue
        rows.append({"id": index, "func": codes, "target": label})

    csv_data = pd.DataFrame(rows, columns=["id", "func", "target"])
    print(f"The size of {cwe_type} csv_data is: {len(csv_data)}")
    csv_data.to_csv(cwe_csv_path, index=False, encoding="utf-8")
    return cwe_csv_path


def main(funded_dir: Path):
    # Add new CWE here, e.g. "CWE-074"
    cwe_list = ["CWE-134", "CWE-191", "CWE-399", "CWE-787"]

    for cwe_type in cwe_list:
        cwe_type_csv = process_cwe_type_directory(funded_dir, cwe_type)

        # Build baseline datasets
        # build_FUNDED(cwe_type_csv)
        # build_ReGVD(cwe_type_csv)
        # build_ReVeal(cwe_type_csv)
        # build_IVDetect(cwe_type_csv)
        # build_AMPLE(cwe_type_csv)
        # build_Devign(cwe_type_csv)

        # Build VDHGAN dataset (uncomment when needed)
        build_VDHGAN(cwe_type_csv, dataset_name="FUNDED", dataset_alias=cwe_type)


if __name__ == "__main__":
    funded_dir = get_Dataset_dir() / "FUNDED"
    main(funded_dir)
