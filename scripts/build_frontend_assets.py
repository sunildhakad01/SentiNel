"""Prepare the files that the static frontend serves next to its own code.

- ``public/engine``: the ``sentinel`` package, the champion artifact and the River wheel for
  Pyodide, so that a browser runs exactly the code that is tested here.
- ``public/data``: published benchmark results, copied from ``reports`` without modification.
"""

import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel import __version__

PUBLIC = ROOT / "frontend" / "public"
WHEEL = "river-0.27.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl"
PYODIDE = "314.0.8"
REPORTS = {
    "benchmark/research.json": "benchmark.json",
    "training.json": "training.json",
    "ulb.json": "ulb.json",
}


def river_wheel(target: Path) -> str:
    """Download the wheel from PyPI and check it against the published SHA-256."""
    with urllib.request.urlopen("https://pypi.org/pypi/river/0.27.0/json", timeout=60) as r:
        entry = next(u for u in json.load(r)["urls"] if u["filename"] == WHEEL)
    expected = entry["digests"]["sha256"]
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        with urllib.request.urlopen(entry["url"], timeout=120) as r:  # noqa: S310 (checksum verified below)
            data = r.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit("river wheel: checksum mismatch")
        target.write_bytes(data)
    return expected


def main() -> None:
    engine, data = PUBLIC / "engine", PUBLIC / "data"
    engine.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    digest = river_wheel(engine / WHEEL)

    champion = json.loads((ROOT / "artifacts/champion/registry.json").read_text())
    artifact = next(r for r in champion["models"].values() if r["state"] == "champion")["artifact_uri"]
    with zipfile.ZipFile(engine / "sentinel.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "sentinel").rglob("*.py")):
            z.write(f, f.relative_to(ROOT))
        z.write(ROOT / "artifacts/champion" / Path(artifact).name, "champion.json")
    size = sum(f.stat().st_size for f in engine.iterdir())
    manifest = {"sentinel": __version__, "pyodide": PYODIDE, "river_wheel": WHEEL, "river_sha256": digest,
                "archive_sha256": hashlib.sha256((engine / "sentinel.zip").read_bytes()).hexdigest()}  # fmt: skip
    (engine / "manifest.json").write_text(json.dumps(manifest, indent=1))

    for source, name in REPORTS.items():
        shutil.copyfile(ROOT / "reports" / source, data / name)
    shutil.copyfile(ROOT / "artifacts/champion/registry.json", data / "registry.json")
    print(f"engine {size / 1e6:.1f} MB, data {sum(f.stat().st_size for f in data.iterdir()) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
