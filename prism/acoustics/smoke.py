"""Run real rendering and inference on a consented local clip."""

import argparse
import json
import time
from pathlib import Path

import config
import contracts as ct
from prism.acoustics import api, assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="consented WAV, 1-10 s")
    args = parser.parse_args()
    x = assets.read_audio(args.clip).astype("float32").clip(-1, 1)
    ct.validate_audio(x, source=True)
    report = {"input_sha256": assets.sha256(args.clip), "samples": x.size, "runs": []}
    failed = False
    settings = [(room, "none") for room in ct.ROOMS] + [("bedroom", n) for n in assets.SCENES]
    for room, noise in settings:
        run = {"room": room, "noise": noise, "snr_db": config.DEFAULT_SNR}
        start = time.perf_counter()
        try:
            y = api.render(x, room=room, noise=noise)
            run["samples"] = y.size
            run["estimate"] = api.estimate(y)
        except ct.MissingWeights as exc:
            run["error"], failed = str(exc), True
        run["seconds"] = round(time.perf_counter() - start, 3)
        report["runs"].append(run)
    print(json.dumps(report, indent=2, allow_nan=False))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
