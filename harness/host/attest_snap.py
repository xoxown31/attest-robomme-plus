"""ATTEST: code-history snapshot of a workspace: copy its code files (template/attest/revision.py selection) to
<run>/code_history/<HHMMSS>_<revision>/ if that revision has no snapshot yet. python attest_snap.py <run_dir>"""
import shutil, sys, time
from pathlib import Path
sys.path.insert(0, "<ROOT>/memlayer/template/attest")
from revision import revision, code_files  # noqa: E402
R = Path(sys.argv[1]); W = R / "workspace"; H = R / "code_history"; H.mkdir(exist_ok=True)
rev = revision(W)
if not any(p.name.endswith("_" + rev) for p in H.iterdir()):
    d = H / f"{time.strftime('%H%M%S')}_{rev}"
    for rel in code_files(W):
        (d / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(W / rel, d / rel)
    d.mkdir(exist_ok=True)
