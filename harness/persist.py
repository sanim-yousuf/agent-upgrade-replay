"""Keep run state across Kaggle sessions.

Kaggle wipes /kaggle/working when a session ends, but Batch API jobs keep running.
State (batch ids, ledger, results) must therefore survive:
  1. restore(): copy the newest earlier state found under /kaggle/input (a previous version's output
     or a state dataset you attached) into the working state dir, unless working state is newer.
  2. snapshot(): zip the state dir to /kaggle/working/<name>.zip after every stage (download it, or let
     "Save Version" keep it as notebook output).
  3. push_dataset(): optional, versions a private Kaggle Dataset with the state using the kaggle CLI
     (needs KAGGLE_USERNAME and KAGGLE_KEY secrets).
"""
import json, os, shutil, subprocess, time, zipfile
from pathlib import Path


def _stamp(state_dir):
    p = Path(state_dir) / "STAMP.json"
    return json.loads(p.read_text())["t"] if p.exists() else 0.0


def touch(state_dir, note=""):
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    (Path(state_dir) / "STAMP.json").write_text(json.dumps({"t": time.time(), "note": note}))


def restore(state_dir, name, search_root="/kaggle/input"):
    """Find <search_root>/**/<name>/STAMP.json or <name>.zip and restore the newest one."""
    state_dir = Path(state_dir)
    cands = []
    root = Path(search_root)
    if root.exists():
        for p in root.glob(f"**/{name}/STAMP.json"):
            cands.append((_stamp(p.parent), "dir", p.parent))
        for z in root.glob(f"**/{name}.zip"):
            try:
                with zipfile.ZipFile(z) as zf:
                    t = json.loads(zf.read(f"{name}/STAMP.json"))["t"]
                cands.append((t, "zip", z))
            except Exception:
                pass
    if not cands:
        print(f"restore: no earlier '{name}' state under {search_root}; starting fresh" if not state_dir.exists()
              else f"restore: using existing working state {state_dir}")
        return False
    t, kind, src = max(cands, key=lambda c: c[0])
    if _stamp(state_dir) >= t:
        print(f"restore: working state is up to date ({state_dir})"); return False
    if state_dir.exists():
        shutil.rmtree(state_dir)
    if kind == "dir":
        shutil.copytree(src, state_dir)
    else:
        with zipfile.ZipFile(src) as zf:
            zf.extractall(state_dir.parent)
    print(f"restore: restored state from {src} (saved {time.strftime('%Y-%m-%d %H:%M', time.gmtime(t))} UTC)")
    return True


def snapshot(state_dir, name, out_dir="/kaggle/working"):
    state_dir = Path(state_dir); touch(state_dir, "snapshot")
    z = Path(out_dir) / f"{name}.zip"
    tmp = z.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in state_dir.rglob("*"):
            if p.is_file():
                zf.write(p, Path(name) / p.relative_to(state_dir))
    os.replace(tmp, z)
    return z


def push_dataset(state_dir, slug, title, message="state update"):
    """Version a private Kaggle Dataset (owner/slug) holding the state dir. Returns True on success."""
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return False
    stage = Path("/tmp/state_push") / slug.split("/")[-1]
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(state_dir, stage / Path(state_dir).name)
    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": slug, "licenses": [{"name": "CC0-1.0"}]}))
    exists = subprocess.run(["kaggle", "datasets", "status", slug], capture_output=True).returncode == 0
    cmd = (["kaggle", "datasets", "version", "-p", str(stage), "-m", message, "-r", "zip"] if exists
           else ["kaggle", "datasets", "create", "-p", str(stage), "-r", "zip"])
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("push_dataset:", (r.stdout or r.stderr).strip()[-300:])
    return r.returncode == 0
