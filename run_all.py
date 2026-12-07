"""Reproduce every number in the report: execute the notebooks in order, then rebuild the report.

python run_all.py              # everything (about 1.5 hours on a 4-thread laptop CPU)
python run_all.py --from 03    # resume from a notebook
python run_all.py --only 02    # run one notebook (no report)
python run_all.py --report     # only rebuild report/report.pdf and MODEL_CARD.md from results/
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = [
    "00_data_and_embeddings.ipynb",
    "01_stage1_clustering.ipynb",
    "02_stage2_generative.ipynb",
    "03_stage3_fairness.ipynb",
    "04_stage4_mlops_drift.ipynb",
]


def kernel_for_this_interpreter() -> str:
    """Register a temporary kernel spec that runs *this* Python, so the notebooks see the same packages.

    A plain "python3" kernel may resolve to another Python installed on the machine.
    """
    from ipykernel.kernelspec import write_kernel_spec

    tmp = Path(tempfile.mkdtemp(prefix="voices-kernel-"))
    write_kernel_spec(path=str(tmp / "kernels" / "voices"), overrides={"display_name": "voices"})
    os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, [str(tmp), os.environ.get("JUPYTER_PATH")]))
    return "voices"


def run_notebook(path: Path, kernel: str) -> None:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name=kernel, resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(nb, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="00", help="notebook prefix to start from")
    ap.add_argument("--only", default=None, help="run a single notebook (prefix, e.g. 02) and skip the report")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    args = ap.parse_args()
    if not args.report:
        kernel = kernel_for_this_interpreter()
        for name in NOTEBOOKS:
            if name[:2] < args.start or (args.only and name[:2] != args.only):
                continue
            t0 = time.time()
            print(f"running notebooks/{name} ...", flush=True)
            run_notebook(ROOT / "notebooks" / name, kernel)
            print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)
        if args.only:
            return
    subprocess.run([sys.executable, str(ROOT / "report" / "build_report.py")], check=True)


if __name__ == "__main__":
    main()
