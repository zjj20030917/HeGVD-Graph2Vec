import os
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.AMPLE.build import build_AMPLE
from baseline.Devign.build import build_Devign
from baseline.FUNDED.build import build_FUNDED
from baseline.IVDetect.build import build_IVDetect
from baseline.ReGVD.build import build_ReGVD
from baseline.ReVeal.build import build_ReVeal
from baseline.VDHGAN.build import build_VDHGAN
from util.file_util import load_json_file
from util.path_util import get_Dataset_dir


def process_json_data(reveal_dir: Path):
    """Convert Reveal non-vulnerables/vulnerables json to chrome.csv and debian.csv."""
    chrome_csv = reveal_dir / "chrome" / "chrome.csv"
    debian_csv = reveal_dir / "debian" / "debian.csv"

    if chrome_csv.exists() and debian_csv.exists():
        return

    non_vulnerables_json = reveal_dir / "non-vulnerables.json"
    vulnerables_json = reveal_dir / "vulnerables.json"

    label0_data = load_json_file(non_vulnerables_json)
    label1_data = load_json_file(vulnerables_json)
    if label0_data is None:
        raise FileNotFoundError(non_vulnerables_json)
    if label1_data is None:
        raise FileNotFoundError(vulnerables_json)

    for item in label0_data:
        item["target"] = 0
    for item in label1_data:
        item["target"] = 1

    json_data = label0_data + label1_data
    print(f"The size of Reveal is: {len(json_data)}")

    chrome_list = [x for x in json_data if x.get("project") == "chrome"]
    debian_list = [x for x in json_data if x.get("project") == "debian"]
    print(f"The size of chrome is: {len(chrome_list)}")
    print(f"The size of debian is: {len(debian_list)}")

    (reveal_dir / "chrome").mkdir(parents=True, exist_ok=True)
    chrome_df = pd.DataFrame(chrome_list)
    chrome_df.rename(columns={"project": "dataset", "code": "func"}, inplace=True)
    chrome_df["id"] = np.arange(len(chrome_df))
    chrome_df.to_csv(chrome_csv, index=False, encoding="utf-8")

    (reveal_dir / "debian").mkdir(parents=True, exist_ok=True)
    debian_df = pd.DataFrame(debian_list)
    debian_df.rename(columns={"project": "dataset", "code": "func"}, inplace=True)
    debian_df["id"] = np.arange(len(debian_df))
    debian_df.to_csv(debian_csv, index=False, encoding="utf-8")


def main(reveal_dir: Path):
    process_json_data(reveal_dir)

    # chrome
    chrome_csv = reveal_dir / "chrome" / "chrome.csv"
    # build_ReGVD(chrome_csv)
    # build_FUNDED(chrome_csv)
    # build_ReVeal(chrome_csv)
    # build_IVDetect(chrome_csv)
    # build_AMPLE(chrome_csv)
    # build_Devign(chrome_csv)
    build_VDHGAN(chrome_csv, dataset_name="Reveal", dataset_alias="chrome")

    # debian
    debian_csv = reveal_dir / "debian" / "debian.csv"
    # build_ReGVD(debian_csv)
    # build_FUNDED(debian_csv)
    # build_ReVeal(debian_csv)
    # build_IVDetect(debian_csv)
    # build_AMPLE(debian_csv)
    # build_Devign(debian_csv)
    build_VDHGAN(debian_csv, dataset_name="Reveal", dataset_alias="debian")


if __name__ == "__main__":
    reveal_dir = get_Dataset_dir() / "Reveal"
    main(reveal_dir)
