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


def process_json_data(devign_dir: Path):
    """Convert Devign function.json into FFmpeg.csv and qemu.csv."""
    ffmpeg_csv = devign_dir / "FFmpeg" / "FFmpeg.csv"
    qemu_csv = devign_dir / "qemu" / "qemu.csv"

    if ffmpeg_csv.exists() and qemu_csv.exists():
        return

    function_json = devign_dir / "function.json"
    json_data = load_json_file(function_json)
    if json_data is None:
        raise FileNotFoundError(function_json)

    print(f"The size of Devign is: {len(json_data)}")

    filtered = []
    for item in json_data:
        func = str(item.get("func", "")).replace("\n\n", "\n")
        if func.count("\n") <= 100:
            new_item = dict(item)
            new_item["func"] = func
            filtered.append(new_item)

    print(f"After filter, the size of Devign is: {len(filtered)}")

    ffmpeg_list = [x for x in filtered if x.get("project") == "FFmpeg"]
    qemu_list = [x for x in filtered if x.get("project") == "qemu"]
    print(f"The size of FFmpeg is: {len(ffmpeg_list)}")
    print(f"The size of qemu is: {len(qemu_list)}")

    (devign_dir / "FFmpeg").mkdir(parents=True, exist_ok=True)
    ffmpeg_df = pd.DataFrame(ffmpeg_list)
    ffmpeg_df.rename(columns={"project": "dataset"}, inplace=True)
    ffmpeg_df["id"] = np.arange(len(ffmpeg_df))
    ffmpeg_df.to_csv(ffmpeg_csv, index=False, encoding="utf-8")

    (devign_dir / "qemu").mkdir(parents=True, exist_ok=True)
    qemu_df = pd.DataFrame(qemu_list)
    qemu_df.rename(columns={"project": "dataset"}, inplace=True)
    qemu_df["id"] = np.arange(len(qemu_df))
    qemu_df.to_csv(qemu_csv, index=False, encoding="utf-8")


def main(devign_dir: Path):
    process_json_data(devign_dir)

    # FFmpeg
    ffmpeg_csv = devign_dir / "FFmpeg" / "FFmpeg.csv"
    # build_ReGVD(ffmpeg_csv)
    # build_FUNDED(ffmpeg_csv)
    # build_ReVeal(ffmpeg_csv)
    # build_IVDetect(ffmpeg_csv)
    # build_AMPLE(ffmpeg_csv)
    # build_Devign(ffmpeg_csv)
    build_VDHGAN(ffmpeg_csv, dataset_name="Devign", dataset_alias="FFmpeg")

    # qemu
    qemu_csv = devign_dir / "qemu" / "qemu.csv"
    # build_ReGVD(qemu_csv)
    # build_FUNDED(qemu_csv)
    # build_ReVeal(qemu_csv)
    # build_IVDetect(qemu_csv)
    # build_AMPLE(qemu_csv)
    # build_Devign(qemu_csv)
    build_VDHGAN(qemu_csv, dataset_name="Devign", dataset_alias="qemu")


if __name__ == "__main__":
    devign_dir = get_Dataset_dir() / "Devign"
    main(devign_dir)
