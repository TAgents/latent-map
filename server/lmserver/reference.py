"""Bootstrap the pinned model and a locally rebuilt reference projection."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "thinkingmachines/Inkling-2-Mini"
# The checkpoint recorded in spike/REPORT.md, not the current Hugging Face main.
MODEL_REVISION = "b85c3cfa615fc413cc9af3379f491b963f3b586a"
REFERENCE_DIR = ROOT / "server" / ".cache" / f"map-v1-{MODEL_REVISION}"
MAP_FILES = ("block2.npz", "block2.json", "norms_v1.json")


def model_snapshot(*, download: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=MODEL_REPO, revision=MODEL_REVISION, token=False,
        local_files_only=not download,
        allow_patterns=["*.json", "*.jinja", "*.model", "*.safetensors"],
    ))


def map_ready(directory: Path) -> bool:
    return all((directory / name).is_file() for name in MAP_FILES)


def build_reference_map(model: Path, target: Path = REFERENCE_DIR) -> None:
    if map_ready(target):
        return
    if target.exists():
        raise RuntimeError(f"Incomplete map at {target}; move it aside before retrying setup.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-map-", dir=target.parent) as tmp:
        stage = Path(tmp)
        basemap = stage / "basemap"
        prototype = stage / "prototype"
        (basemap / "data").mkdir(parents=True)
        prototype.mkdir()
        shutil.copytree(ROOT / "basemap" / "mapbuild", basemap / "mapbuild")
        for name in ("collect_states.py", "build_map.py"):
            shutil.copy2(ROOT / "basemap" / name, basemap / name)
        shutil.copy2(ROOT / "basemap" / "data" / "corpus_v1.jsonl",
                     basemap / "data" / "corpus_v1.jsonl")
        shutil.copy2(ROOT / "prototype" / "build_norms.py", prototype / "build_norms.py")
        env = {**os.environ, "HF_HUB_OFFLINE": "1",
               "PYTHONPATH": os.pathsep.join((str(basemap), str(ROOT / "spike")))}
        for cwd, args in [
            (basemap, ["collect_states.py", "v1", "--model", str(model)]),
            (basemap, ["build_map.py", "v1", "--block", "block2"]),
            (prototype, ["build_norms.py", "v1"]),
        ]:
            subprocess.run([sys.executable, *args], cwd=cwd, env=env, check=True)
        built = basemap / "bundle_v1"
        shutil.copy2(prototype / "norms_v1.json", built / "norms_v1.json")
        if not map_ready(built):
            raise RuntimeError("The reference map build did not produce all required files.")
        try:
            built.rename(target)
        except OSError:
            if not map_ready(target):
                raise


def main() -> None:
    print(f"Fetching {MODEL_REPO} at {MODEL_REVISION} (about 20 GB on the first run)…", flush=True)
    model = model_snapshot(download=True)
    if not map_ready(REFERENCE_DIR):
        print("Rebuilding the reference map from the checked-in corpus. This can take a while.", flush=True)
        build_reference_map(model)
    print("Setup complete. Start the inspector with ./server/run.sh", flush=True)


if __name__ == "__main__":
    main()
