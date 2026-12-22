from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parent
out = base / "runs"
out.mkdir(exist_ok=True)

def run_fold(fold):
    print("Starting CPU fold", fold, flush=True)
    with (out / f"fold_{fold}_search.log").open("w") as log:
        subprocess.run([sys.executable, "-u", str(base / "run_search.py"), "--fold", str(fold)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Completed CPU fold", fold, flush=True)

with ThreadPoolExecutor(max_workers=3) as executor:
    list(executor.map(run_fold, range(1, 6)))
subprocess.run([sys.executable, "-u", str(base / "run_search.py"), "--finalize"], check=True)
