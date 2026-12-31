# Runtime asset register

All paths are relative to the approved workstation cache and mirrored under `.cache/` in a fresh deployment checkout. All 13 rows are required for full functionality, local and Git-ignored. Content and ECAPA can be explicitly fetched. Supply all acoustics and recovery files manually from the approved private cache. See [source terms and restrictions](../THIRD_PARTY.md#frozen-workstation-assets).

The [release freeze](../reports/release/phase2c/freeze.json) anchors every SHA-256 below. Content fetch checks all four files, ECAPA verifies the checkpoint with architecture defined in code, and the recovery loader checks its selected files. The room manifest binds the trusted joblib and scikit-learn version. The noise index binds both renders and also mentions unused training splits. Check the entire tree before deserializing any model.

| Relative path | Purpose | Bytes | SHA-256 |
|---|---|---:|---|
| acoustics/model/model.json | Forest metadata | 693 | 41dd52620d57181db6eaafb006d1f80908e121e7a03b34304cfdbe44f82b789f |
| acoustics/model/room_rf.joblib | Room classifier | 3545161 | 732f32f4aa0e71ca0988f3f0d662658ec7cdafe921cf0e65a721099f1ece2148 |
| acoustics/noise/assets.json | Noise index | 690 | 1ce03c2b54ec7544cd0d432cb508bad104a536efe68f4562dc4abbaa90b6f009 |
| acoustics/noise/render/forest.wav | Forest render | 1520044 | d6f4c943bef3961d66119dca13b2c4d285b4d0132127e0f5dc8724644628ece5 |
| acoustics/noise/render/traffic.wav | Traffic render | 1564844 | dd3a8bad083bdb9a376384e488f7ede8c184f781f08ca2eefa9ad46fe4c468da |
| content/3d3d5dee26484f91867d81cb899cfcf72b96be6c/config.json | ASR configuration | 2227 | f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb |
| content/3d3d5dee26484f91867d81cb899cfcf72b96be6c/model.bin | ASR weights | 145216508 | 2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef |
| content/3d3d5dee26484f91867d81cb899cfcf72b96be6c/tokenizer.json | Tokenization | 2128466 | 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df |
| content/3d3d5dee26484f91867d81cb899cfcf72b96be6c/vocabulary.txt | Token vocabulary | 422309 | ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf |
| voice/spkrec-ecapa-voxceleb/embedding_model.ckpt | ECAPA speaker weights | 83316686 | 0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2 |
| voice/style-recovery-v2-seed42/label_order.json | Class order | 46 | e45bdc4daebb239932aa6ad75b9ba9e2f4d41e248c3f16fa0ed40034803cb6bb |
| voice/style-recovery-v2-seed42/preprocessor.npz | Feature scaling | 1968 | a6e19557e20e5acad3804ced5712b94b561b1053ec7211f7d9c2e364d7177471 |
| voice/style-recovery-v2-seed42/style_encoder_lambda0.0.pt | Emotion weights | 4693 | e6f68b27fee21d65b4659f4ee3b6dc9d03aa5aa69c0300c6780092ae0a0f2602 |

Total **237,724,335 bytes (226.71 MiB)**. Excluded installer metadata and paired weights add 5,234 bytes to the source.
