"""Write the fixed test and validation sets (README Section 4).

Run once from the repo root:   python scripts/make_test_sets.py
The files are committed so every method is scored on identical bytes;
do not regenerate them on your own machine (numpy streams can differ
between versions).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generator import generate, save  # noqa: E402

NUS = {"3": 3.0, "5": 5.0, "10": 10.0, "inf": np.inf}
T_O = 30
A_GRID = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0])


def main():
    test_dir, val_dir = ROOT / "data" / "test", ROOT / "data" / "val"
    test_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    for i, (name, nu) in enumerate(NUS.items()):
        main_set = generate(2000, 1001 + i, nu=nu, switch="prior")
        save(test_dir / f"main_nu{name}.npz", main_set)

        inj = generate(500, 2001 + i, nu=nu, switch="none")
        save(test_dir / f"inject_nu{name}.npz", inj,
             t_o=np.int64(T_O), a_grid=A_GRID)

    val = generate(2000, 3000, nu=None, switch="prior")
    save(val_dir / "val.npz", val)

    for p in sorted((ROOT / "data").rglob("*.npz")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
