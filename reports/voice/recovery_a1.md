# Voice Recovery A.1 | Original experimental bundle

Ready for controlled CPU integration on fix/voice-integration (4f6bb34). Keep lambda 0.1 provisional. Both original experiments replayed successfully. The paired model gave one label across all five personal clips. Expose it as an experimental prediction only. These clips have no verified emotion labels.

## Installation and provenance

Read sandhya_M2_Training.ipynb as JSON only. Inspected all 22 handover ZIP entries. The augmentation folders contain manifests. No scripts, notebooks or augmentation ran. From handover/M2_Training_Outputs take only the two .pt files from data/training_output and the last two files below from the output root. Require unique ZIP names, read by exact key into fresh exclusive files under a system temp directory, check SHA-256, then run `python -m prism.voice.fetch --style-dir STAGING`. All four hashes passed again in ignored .cache/voice/style. No download or replacement.

| File | SHA-256 |
|---|---|
| style_encoder_lambda0.0.pt | 4c7a096514af02f9438063ab420491086d4baf1de8dc475bb1827471dfa2d008 |
| style_encoder_lambda0.1.pt | 0652d14a398fe3761d46a112f5331166ad2b69402b10261756dffd51a785e66c |
| preprocessor.npz | 5b0508ee07572697efa01982dfa763e1f01c9eaa91f57f883ecf741630aa2204 |
| label_order.json | d621dcb68a698a00948d75469e8558ec03d1f8b8688345d5996a0f85593121d8 |

Keep style immutable as original-v1. For B/C use new sibling directories style-b-v1 and style-c-v1 with all four hashes, code revision, split, feature order and environment recorded per bundle. Refuse existing destinations. Require explicit version selection and reload on change before switching the app. Today the loader points only to style.

## Compatibility and independent replay

Notebook cells 26–27 call the module training implementation. Both configs use seed 42, Adam 0.001, 32 pairs, 30 epochs. train.py scores dry argmax only, macro averages all four classes and clones the state at strict improvements. Config maxima first occurred at epochs 25 and 30. Later unexecuted definitions were not used as run evidence.

Compared original e9e44c2 voice/train.py with recovered code. WORLD DIO and StoneMask use float64 and 10 ms hops. Reuse of measured F0 preserves the calculation. Order matches NPZ names exactly. Mean, population SD, p10, p90 for voiced natural-log F0 then the same for nonoverlapping 160-sample natural-log RMS frames (rounded frame count, floor 1e-8), voiced fraction and seconds. All three statistics arrays finite, shape (10,), SD positive. Load NPZ with allow_pickle=False (also NumPy default), impute medians, subtract means, divide by SDs and cast float32. Both strict weights_only CPU loads matched every key with finite tensors. Linear weights (16,10), (8,16), (4,8) and biases 16,8,4. ReLU only after the first layer.

RAVDESS local speech ZIP, 1,464 entries. Streamed only Actor_17 through Actor_20, matching 03-01-emotion-intensity-statement-repetition-actor.wav, codes 01/03/04/05. Used training mono float32 polyphase conversion to 16 kHz then SoundFile default WAV PCM16 write/read in memory as in train.py lines 256–257 and 514–521. No wet generation. All 112 dry validation takes. Rows true, columns predicted in neutral, happy, sad, angry order. Supports 16/32/32/32.

| Original lambda | Recorded macro-F1 | New macro-F1 | Confusion rows |
|---|---:|---:|---|
| 0 | 0.5020216562077027 | 0.5020216562077027 | 12 1 3 0 / 4 14 1 13 / 10 3 9 10 / 1 4 5 22 |
| 0.1 | 0.4851195425576009 | 0.485119542557601 | 10 1 5 0 / 5 16 1 10 / 9 5 10 8 / 1 7 5 19 |

Only floating-point rounding differs. For the 16 normal-intensity statement 01 repetition 01 clips, independently calculated WORLD features matched within 1e-6 absolute tolerance plus NumPy default relative tolerance. Explicit affine and ReLU computation matched both models with maximum logit difference 0. Production style agreed with direct paired argmax on 16/16.

## Consented style runs

Network connects and DNS blocked by Python audit hook, HF offline. Same cached bundle throughout. Checked unchanged input, duration, RMS, median voiced Hz and 10 ms track length. RSS is sampled working set. First call includes lazy imports during concurrent environment installation. Warm median 128.9 ms.

| Clip | s | Hz | dBFS | Voiced/frames | Predicted | ms | MiB |
|---|---:|---:|---:|---:|---|---:|---:|
|01|5.3973|222.0147|-36.6813|162/540|angry|13055.13|245.4|
|02|4.8213|204.9390|-33.9007|304/483|angry|126.99|246.4|
|03|6.1867|195.7583|-35.3962|364/619|angry|130.83|248.6|
|04|6.1440|194.6859|-36.3126|301/615|angry|184.04|249.8|
|05|6.5707|197.5001|-35.6670|391/658|angry|121.34|249.5|

## Matched ECAPA comparisons

Cached 32 embeddings in process only. Four actors × four emotions × statement 01 × normal intensity × both repetitions. Same actor uses different repetitions. Different actors use all six unordered actor pairs per condition with repetition also matched. Dot products of unit vectors, population SD. No observed range overlap. This small sample establishes neither a threshold nor recognition accuracy. Combined validation and speaker loop took 62.97 s and ended at 512.2 MiB RSS.

```json
{"fields":["pairs","mean","median","sd","min","max"],"same":[16,0.737853,0.763135,0.087274,0.559474,0.855111],"different":[48,0.146935,0.140942,0.084324,-0.000339,0.356143]}
```

## Historical only

Executed notebook outputs 29 and 60. Probes fit on actors 01–16 and evaluated on 21–24. No held-out audio opened here.

| Lambda | Dry test F1 | Wet test F1 | Latent MSE | Logistic BA | Forest BA |
|---|---:|---:|---:|---:|---:|
|0|0.4486|0.4033|0.278642|0.6786|0.6429|
|0.1|0.4274|0.4701|0.172491|0.6071|0.6027|

B/C should address deterministic exponential filters, ineffective and repeated augmentation seeds and unequal batch ordering across lambdas. Keep corrected experiments separate.

## Environment and checks

Windows CPU, Python 3.11.18. All three environments share Gradio 6.34.0, NumPy 2.4.6, SciPy 1.17.1, SoundFile 0.14.0, pytest 9.2.0 and Ruff 0.17.8. Voice and acoustics share scikit-learn 1.9.1 and joblib 1.6.0. Voice adds torch and torchaudio 2.8.0+cpu, SpeechBrain 1.0.3, pyworld 0.3.5, requests 2.32.5 and psutil 7.2.2. Content uses faster-whisper 1.2.1, ctranslate2 4.6.3, jiwer 4.0.0, RapidFuzz 4.0.1 and psutil 7.2.2.

No direct pin conflict seen. Installed differences in content / voice / acoustics order are FastAPI 0.168.4 / 0.168.5 / 0.168.5, httpcore2 and httpx2 each 2.18.1 / 2.18.2 / 2.18.2, setuptools 84.2.1 / 80.9.0 / 79.0.1 and Typer 0.29.5 / 0.29.5 / 0.30.1. Resolve and test one clean Day 4 lock including CPU wheels, sklearn and joblib. No combined environment or UI work in this audit.

A fresh process with an empty temporary cache returned emotion None, 219.89 Hz, -23.01 dBFS, 2 s and 201 frames on a 220 Hz synthetic tone. The real bundle was left in place. The actual style and speaker runs above used the smoke reader and production API. No repeat of pitch editing, training or unrelated model tests. SpeechBrain emitted torchaudio backend and AMP deprecation warnings.

| Command in voice .venv | Outcome |
|---|---|
| python -m pip check | Clean |
| python scripts/preflight.py | Ready |
| python -m pytest -q tests/voice -rs | 49 passed, 8 deselected |
| python -m pytest -q tests -rs and python -m pytest -q | Each 92 passed, 8 deselected |
| python -m ruff check . and python -m ruff format --check . | Passed, 63 formatted |
| git diff --check and git status --short | Clean tracked diff, only this untracked report |

No skipped tests or failures. Default exclusions include five model and three slow tests. Only this report added outside ignored caches. No source correction required.
