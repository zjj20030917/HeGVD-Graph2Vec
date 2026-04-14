import json
import os
import random
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from util.path_util import project_dir


@dataclass
class VDHGANWorkspace:
    dataset_flag: str
    base_dir: Path
    raw_json_path: Path
    split_train_path: Path
    split_valid_path: Path
    split_test_path: Path
    func_dir: Path
    parsed_dir: Path
    wv_model_dir: Path
    wv_model_name: str
    output_dir: Path
    source_dir: Path
    results_dir: Path
    bin_paths: List[Path]


def _sanitize_name(name: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_\-]", "_", str(name))
    return value.strip("_") or "dataset"


def _normalize_func_text(func: str) -> str:
    text = str(func)
    if "\n^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^" in text:
        text = text.split("\n^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^", 1)[0]
    if "\n------------------------------------" in text:
        text = text.split("\n------------------------------------", 1)[0]
    return text.strip()


def _workspace_for(csv_path: Path, dataset_name: str, dataset_alias: str) -> VDHGANWorkspace:
    dataset_key = dataset_name.lower()
    if dataset_key not in {"funded", "devign", "reveal"}:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    # Keep all VDHGAN artifacts inside the current sub-dataset folder, e.g. C-CWE-074/VDHGAN
    base_dir = csv_path.parent / "VDHGAN"
    flag_map = {"funded": "Fan", "devign": "devign", "reveal": "Reveal"}
    dataset_flag = flag_map[dataset_key]

    safe_alias = _sanitize_name(dataset_alias)
    raw_dir = base_dir / "raw_code"
    split_dir = base_dir / "data_split"
    func_dir = base_dir / "func"
    parsed_dir = base_dir / "parsed"
    wv_model_dir = base_dir / "wv_models"
    output_dir = base_dir / "HAN_ECD"
    results_dir = base_dir / "results"

    return VDHGANWorkspace(
        dataset_flag=dataset_flag,
        base_dir=base_dir,
        raw_json_path=raw_dir / "function.json",
        split_train_path=split_dir / "train_raw_code.json",
        split_valid_path=split_dir / "valid_raw_code.json",
        split_test_path=split_dir / "test_raw_code.json",
        func_dir=func_dir,
        parsed_dir=parsed_dir,
        wv_model_dir=wv_model_dir,
        wv_model_name=f"{safe_alias}_subtoken_data",
        output_dir=output_dir,
        source_dir=raw_dir,
        results_dir=results_dir,
        bin_paths=[
            output_dir / "devign.bin",
            output_dir / "Reveal.bin",
            output_dir / "Fan.bin",
            output_dir / "Fan_small.bin",
        ],
    )


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def _run_command(command: List[str], cwd: Path, env: Dict[str, str] = None) -> None:
    completed = subprocess.run(command, cwd=str(cwd), env=env, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}"
        )


def _prepare_runtime_env() -> Dict[str, str]:
    env = os.environ.copy()
    path_parts: List[str] = []

    # Prefer local JDK8 for old joern runtime compatibility.
    jdk_candidates = [
        project_dir().parent / "tools" / "jdk8" / "jdk8u482-b08",
        project_dir().parent / "tools" / "jdk8",
    ]
    for jdk_home in jdk_candidates:
        java_exe = jdk_home / "bin" / "java.exe"
        if java_exe.exists():
            env["JAVA_HOME"] = str(jdk_home)
            path_parts.append(str(jdk_home / "bin"))
            break

    # Allow Gradle/legacy scripts to call python3 on Windows.
    py3_shim_dir = project_dir().parent / "tools" / "python3shim"
    if py3_shim_dir.exists():
        path_parts.append(str(py3_shim_dir))

    if path_parts:
        env["PATH"] = ";".join(path_parts + [env.get("PATH", "")])
    return env


def _split_records(records: List[Dict], train_ratio: float, valid_ratio: float, seed: int):
    random.Random(seed).shuffle(records)
    total = len(records)
    train_num = int(total * train_ratio)
    valid_num = int(total * valid_ratio)
    train_data = records[:train_num]
    valid_data = records[train_num: train_num + valid_num]
    test_data = records[train_num + valid_num:]
    return train_data, valid_data, test_data


def _prepare_records(csv_path: Path, prefix: str) -> List[Dict]:
    df = pd.read_csv(csv_path)
    if "func" not in df.columns or "target" not in df.columns:
        raise ValueError(f"{csv_path} must include func/target columns.")
    if "id" not in df.columns:
        df = df.copy()
        df["id"] = range(len(df))

    records: List[Dict] = []
    used_graph_names = set()
    for _, row in df.iterrows():
        func = _normalize_func_text(row["func"])
        if not func:
            continue
        target = int(float(row["target"]))
        sample_id = _sanitize_name(row["id"])
        graph_name = f"{prefix}_{sample_id}"
        if graph_name in used_graph_names:
            graph_name = f"{graph_name}_{len(used_graph_names)}"
        used_graph_names.add(graph_name)
        records.append(
            {
                "graph_name": graph_name,
                "func": func,
                "target": target,
            }
        )
    if not records:
        raise RuntimeError(f"No valid samples found in {csv_path}.")
    return records


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _export_c_files(records: List[Dict], func_dir: Path) -> None:
    _reset_dir(func_dir)
    for item in records:
        file_path = func_dir / f"{item['graph_name']}.c"
        file_path.write_text(item["func"], encoding="utf-8", errors="ignore")


def _clear_stale_bins(bin_paths: List[Path]) -> None:
    for path in bin_paths:
        if path.exists():
            path.unlink()


def _normalize_shell_line_endings(vdhgan_root: Path) -> None:
    targets = [
        vdhgan_root / "data_processing" / "joern" / "slicer.sh",
        vdhgan_root / "data_processing" / "joern" / "joern" / "joern" / "joern-parse",
    ]
    for file_path in targets:
        if not file_path.exists():
            continue
        raw = file_path.read_bytes()
        normalized = raw.replace(b"\r\n", b"\n")
        if normalized != raw:
            file_path.write_bytes(normalized)


def _validate_joern_runtime(vdhgan_root: Path) -> None:
    joern_root = vdhgan_root / "data_processing" / "joern" / "joern" / "joern"
    jar_paths = [
        joern_root / "projects" / "extensions" / "joern-fuzzyc" / "build" / "libs" / "joern-fuzzyc.jar",
        joern_root / "projects" / "extensions" / "jpanlib" / "build" / "libs" / "jpanlib.jar",
    ]
    missing = [str(p) for p in jar_paths if not p.exists()]
    if missing:
        hint = joern_root / "build.sh"
        raise RuntimeError(
            "joern runtime jars are missing. Please build joern first.\n"
            f"Missing: {missing}\n"
            f"Try: cd {joern_root} && bash {hint.name}"
        )


def _run_vdhgan_preprocess(workspace: VDHGANWorkspace) -> None:
    vdhgan_root = project_dir().parent / "VDHGAN" / "VDHGAN-main"
    python_exec = sys.executable
    runtime_env = _prepare_runtime_env()

    process_folder_script = vdhgan_root / "data_processing" / "joern" / "process_folder.py"
    if not process_folder_script.exists():
        raise FileNotFoundError(f"Missing script: {process_folder_script}")

    _normalize_shell_line_endings(vdhgan_root)
    _validate_joern_runtime(vdhgan_root)

    _reset_dir(workspace.parsed_dir)
    _reset_dir(workspace.output_dir)
    workspace.wv_model_dir.mkdir(parents=True, exist_ok=True)
    workspace.results_dir.mkdir(parents=True, exist_ok=True)

    _run_command(
        [
            python_exec,
            str(process_folder_script),
            "--file_path",
            str(workspace.func_dir),
            "--out_dir",
            str(workspace.parsed_dir),
            "--start",
            "0",
            "--end",
            "-1",
        ],
        cwd=process_folder_script.parent,
        env=runtime_env,
    )

    parsed_ok = len(list(workspace.parsed_dir.glob("*/nodes.csv")))
    if parsed_ok == 0:
        raise RuntimeError(
            "joern parsing produced 0 samples. Please check bash/joern environment."
        )

    _run_command(
        [
            python_exec,
            "word2vec.py",
            "--data_paths",
            str(workspace.split_train_path),
            "-bin",
            str(workspace.wv_model_dir),
            "-n",
            workspace.wv_model_name,
        ],
        cwd=vdhgan_root / "data_processing",
        env=runtime_env,
    )

    _run_command(
        [
            python_exec,
            "cpg_generate.py",
            "--dataset",
            workspace.dataset_flag,
            "--csv",
            str(workspace.parsed_dir),
            "--src",
            str(workspace.source_dir),
            "--json_files",
            str(workspace.split_train_path),
            str(workspace.split_test_path),
            str(workspace.split_valid_path),
            "--wv",
            str(workspace.wv_model_dir / workspace.wv_model_name),
            "--output_dir",
            str(workspace.output_dir),
        ],
        cwd=vdhgan_root / "data_processing",
        env=runtime_env,
    )


def build_VDHGAN(
    csv_path: Path,
    dataset_name: str,
    dataset_alias: str = None,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    seed: int = 42,
    run_preprocess: bool = True,
):
    """Convert csv(id,func,target) into VDHGAN-ready dataset and optionally run full preprocessing."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    vdhgan_root = project_dir().parent / "VDHGAN" / "VDHGAN-main"
    if not vdhgan_root.exists():
        raise FileNotFoundError(f"VDHGAN project not found: {vdhgan_root}")

    alias = dataset_alias if dataset_alias else csv_path.stem
    prefix = _sanitize_name(alias)
    workspace = _workspace_for(csv_path=csv_path, dataset_name=dataset_name, dataset_alias=alias)

    records = _prepare_records(csv_path=csv_path, prefix=prefix)
    train_data, valid_data, test_data = _split_records(
        records=records, train_ratio=train_ratio, valid_ratio=valid_ratio, seed=seed
    )

    _write_json(workspace.raw_json_path, records)
    _write_json(workspace.split_train_path, train_data)
    _write_json(workspace.split_valid_path, valid_data)
    _write_json(workspace.split_test_path, test_data)
    _export_c_files(records, workspace.func_dir)
    _clear_stale_bins(workspace.bin_paths)

    meta = {
        "dataset_name": dataset_name,
        "dataset_flag_for_cpg_generate": workspace.dataset_flag,
        "dataset_alias": alias,
        "samples": len(records),
        "train": len(train_data),
        "valid": len(valid_data),
        "test": len(test_data),
        "paths": {
            "raw_json": str(workspace.raw_json_path),
            "split_dir": str(workspace.split_train_path.parent),
            "func_dir": str(workspace.func_dir),
            "parsed_dir": str(workspace.parsed_dir),
            "wv_model_dir": str(workspace.wv_model_dir),
            "han_ecd_dir": str(workspace.output_dir),
            "results_dir": str(workspace.results_dir),
        },
    }
    _write_json(workspace.base_dir / "build_meta.json", meta)

    print(f"[VDHGAN] dataset={dataset_name} alias={alias}")
    print(
        f"[VDHGAN] samples={len(records)} train/valid/test="
        f"{len(train_data)}/{len(valid_data)}/{len(test_data)}"
    )
    print(f"[VDHGAN] workspace: {workspace.base_dir}")

    if run_preprocess:
        _run_vdhgan_preprocess(workspace)
        print(f"[VDHGAN] preprocess done, output dir: {workspace.output_dir}")
    else:
        print("[VDHGAN] preprocess skipped (run_preprocess=False)")
