"""Code revision hash of a workspace (or snapshot): sha256 over the .py files (outside tools/, rollouts/, notes/, scratch/,
demos/, docs/) and everything under assets/, in sorted relative-path order; first 16 hex digits. The rollout service
records exactly this hash for every start."""
import hashlib
from pathlib import Path

SKIP = {"tools", "rollouts", "notes", "scratch", "demos", "docs", "code_history", "__pycache__"}


def code_files(root):
    root = Path(root)
    files = [p for p in root.rglob("*.py")]
    if (root / "assets").exists():
        files += [p for p in (root / "assets").rglob("*") if p.is_file()]
    out = []
    for p in files:
        rel = p.relative_to(root)
        if rel.parts[0] in SKIP or "__pycache__" in rel.parts or p.name == "REVISION":
            continue
        out.append(rel)
    return sorted(set(out), key=str)


def revision(root):
    root = Path(root); h = hashlib.sha256()
    for rel in code_files(root):
        h.update(str(rel).encode()); h.update((root / rel).read_bytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    import sys
    print(revision(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent))
