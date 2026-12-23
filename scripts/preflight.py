"""Run from a checkout before starting PRISM."""

import os
import sys
from importlib import import_module, metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    errors = []
    if sys.version_info[:2] != (3, 11):
        errors.append("Create a Python 3.11 virtual environment.")
    for filename in ("requirements.txt", "requirements-dev.txt"):
        path = ROOT / filename
        if not path.exists():
            errors.append(f"Restore {filename}")
            continue
        for line in path.read_text().splitlines():
            if "==" not in line or line.startswith("#"):
                continue
            name, expected = line.split("==")
            try:
                actual = metadata.version(name)
            except metadata.PackageNotFoundError:
                actual = "missing"
            if actual != expected:
                errors.append(
                    f"{name}: {actual}, expected {expected}. Run python -m pip install -r requirements-dev.txt"
                )
    for folder in (
        "prism/ui",
        "tests/contract",
        "tests/foundation",
        "tests/integration",
        "tests/e2e_voice",
        "tests/e2e_audio",
        "scripts/release",
        "reports/eval_voice",
        "reports/eval_audio",
        "reports/release",
        "docs/architecture",
        "examples",
    ):
        if not (ROOT / folder).is_dir():
            errors.append(f"Restore {folder}/")
    try:
        import config

        if (
            config.ROOT != ROOT
            or config.CACHE.parent != ROOT
            or not 0 < config.SOURCE_MIN_S <= config.SOURCE_MAX_S <= config.PROCESSED_MAX_S
            or config.SAMPLE_RATE != 16000
        ):
            errors.append("Check paths, sample rate and durations in config.py")
        for module in config.MODULES:
            for parent in ("prism", "tests", "reports"):
                if not (ROOT / parent / module).is_dir():
                    errors.append(f"Restore {parent}/{module}")
    except Exception as exc:
        errors.append(f"Check config.py: {exc}")
    for name in [
        "numpy",
        "scipy",
        "soundfile",
        "gradio",
        "contracts",
        "pipeline",
        "app",
        *(
            str(p.relative_to(ROOT).with_suffix("")).replace(os.sep, ".")
            for p in (ROOT / "prism").rglob("*.py")
            if p.stem != "__init__"
        ),
    ]:
        try:
            import_module(name)
        except Exception as exc:
            errors.append(f"Cannot import {name}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Ready: Python 3.11, foundation pins, paths and imports verified.")


if __name__ == "__main__":
    main()
