"""On Windows, run py -3.11 scripts/run_rtx.py from the extracted project."""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-rtx"
PYTHON = ENV / "Scripts/python.exe"
RUN = ROOT / "runs/full_rtx"


def setup():
    # Keep CUDA PyTorch separate from any existing Python installations.
    if not PYTHON.exists():
        subprocess.run([sys.executable, "-m", "venv", ENV], check=True)

    # Match the versions used on the Mac, with a CUDA 12.8 build for the RTX.
    pip = [PYTHON, "-m", "pip", "install"]
    subprocess.run([*pip, "numpy==1.26.1"], check=True)
    index = "https://download.pytorch.org/whl/cu128"
    subprocess.run([*pip, "torch==2.8.0+cu128", "--index-url", index], check=True)


def check_gpu():
    # The launcher switches to the local environment before importing torch.
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the NVIDIA driver and run nvidia-smi.")
    print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__, flush=True)

    # A real matrix multiply catches driver or wheel mismatches before creating a run.
    x = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
    result = x @ x
    if result[0, 0].item() != 128:
        raise RuntimeError("CUDA bfloat16 check failed")
    print("CUDA bfloat16 check passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check CUDA and stop before training")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11):
        parser.error("Use py -3.11 on Windows for this launcher")
    if not (ROOT / "data/val/val.npz").is_file():
        parser.error("Extract the entire folder first. The validation file is missing.")

    if Path(sys.prefix).resolve() != ENV.resolve():
        setup()
        # Relaunch inside the project environment without asking the user to activate it.
        subprocess.run([PYTHON, Path(__file__).resolve(), *sys.argv[1:]], check=True)
        return

    check_gpu()
    if args.check_only:
        return

    # Keep a single schedule so the saved checkpoints show progress as data accumulates.
    command = [
        PYTHON, ROOT / "scripts/train_transformer.py", RUN,
        "--device", "cuda", "--precision", "bf16",
    ]
    if (RUN / "last.pt").is_file():
        command.append("--resume")
    else:
        command.extend([
            "--setting", "full",
            "--steps", "50000",
            "--batch-size", "256",
            "--val-every", "1000",
            "--val-grid",
            "--save-at", "5000", "10000", "25000", "50000",
        ])
    subprocess.run(command, check=True)
    evaluation = [PYTHON, ROOT / "scripts/eval_transformer.py", RUN / "best.pt"]
    subprocess.run([*evaluation, "--device", "cuda"], check=True)


if __name__ == "__main__":
    main()
