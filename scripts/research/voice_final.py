"""Reserved final command. A later, reviewed commit must pin the frozen export."""

import argparse
from pathlib import Path

# No runtime override. Never ship this command in the development source bundle.
FROZEN_EXPORT_SHA256 = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_export", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if not FROZEN_EXPORT_SHA256:
        parser.error("Final evaluation is disabled until selection and freeze review")
    evaluate_final(args.frozen_export, args.archive, args.destination)


def evaluate_final(export, archive, destination):
    import io
    import json
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    import numpy as np
    import torch

    from prism.voice import recovery, train
    from prism.voice import recovery_data as data
    from prism.voice import recovery_metrics as metrics
    from prism.voice.recovery_fit import save

    if not FROZEN_EXPORT_SHA256 or train._sha256_file(export) != FROZEN_EXPORT_SHA256:
        raise ValueError("No approved frozen models")
    meta = data.provenance(archive)
    with ZipFile(export) as bundle, TemporaryDirectory() as tmp:
        info = json.loads(bundle.read("metadata.json"))
        if (
            info["smoke"]
            or meta["archive_sha256"] != data.ARCHIVE_SHA
            or any(info[k] != v for k, v in meta.items())
        ):
            raise ValueError("Frozen experiment mismatch")
        all_rows = data.inspect_archive(archive)
        rows = data.development(all_rows)
        if rows != json.loads(bundle.read("manifest.json")):
            raise ValueError("Manifest mismatch")
        training = [r for r in rows if r["split"] == "train"]
        final = [data.assignment(r) for r in all_rows if r["split"] == "test"]
        if len({r["seed"] for r in rows + final}) != len(all_rows):
            raise ValueError("RIR seed collision")
        destination.mkdir(parents=True, exist_ok=False)
        raw = data.features(archive, training, Path(tmp), meta)
        values = []
        with ZipFile(archive) as z:
            for row in final:
                audio, _ = train._load_audio_mono_16k(io.BytesIO(z.read(row["member"])))
                values.append(
                    [
                        train.extract_style_features(v)
                        for v in data.pair(audio, row["decay"], row["seed"])
                    ]
                )
        records = []
        y = np.array([train.EMOTION_LABELS.index(r["emotion"]) for r in training + final])
        for seed in recovery.SEEDS:
            prefile = Path(tmp) / "preprocessor.npz"
            prefile.write_bytes(bundle.read(f"{seed}/preprocessor.npz"))
            x = train.FeaturePreprocessor.load(prefile).transform(np.concatenate([raw, values]))
            for lam in (0.0, 0.1):
                model = train._build_style_encoder("cpu")
                state = bundle.read(f"{seed}/style_encoder_lambda{lam}.pt")
                model.load_state_dict(
                    torch.load(io.BytesIO(state), map_location="cpu", weights_only=True)
                )
                scores = metrics.evaluate(model, training + final, x, y, score_split="test")
                records.append({"seed": seed, "lambda": lam, **scores})
        save(
            destination / "final.json",
            dict(
                frozen=FROZEN_EXPORT_SHA256,
                manifest=final,
                records=records,
                summary=metrics.summarize(records),
            ),
        )


if __name__ == "__main__":
    main()
