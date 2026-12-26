# PRISM – M2 Handoff: Voice and Style Representation

## 1. Overview

I developed the Voice and Style Representation module for PRISM.

The purpose of this module is to analyse speech, identify emotions, capture speaker characteristics, and work with voice properties such as pitch and speaking style.

This document explains my implementation, the files I added, the evaluation results, and what the team needs to do to integrate my work with the rest of PRISM.

## 2. Features Implemented

### 2.1 Emotion and Style Recognition
- Trained a model using the RAVDESS speech dataset.
- Implemented recognition for four emotions:
  - Neutral
  - Happy
  - Sad
  - Angry
- Developed a style encoder to capture emotional and acoustic information from speech.

### 2.2 Speaker Representation
- Integrated ECAPA-TDNN speaker embeddings.
- These embeddings capture speaker-related voice characteristics.
- The goal is to keep speaker identity information separate from emotional style.

### 2.3 Prosody Processing
- Implemented pitch-related processing.
- Added functionality to work with acoustic properties of speech.
- Developed the prosody module to support voice-style modification.

### 2.4 Training Pipeline
- Prepared dry and wet speech samples.
- Split the dataset by actor to avoid speaker overlap between training, validation, and testing.

Dataset split:
- Training: Actors 01–16 (448 recordings/pairs)
- Validation: Actors 17–20 (112 recordings/pairs)
- Testing: Actors 21–24 (112 recordings/pairs)

### 2.5 Python API
Implemented the main interface in:

`prism/voice/api.py`

The API provides functionality to:
- Analyse speech.
- Predict emotion.
- Return acoustic features.
- Load the trained style encoder.

**Note:** This is currently a Python module, not a deployed HTTP service. The backend team will need to create an adapter, such as a FastAPI endpoint, for frontend or external service integration.

## 3. Files Added or Updated

| File | Purpose |
|---|---|
| `PRISM_M2_Training.ipynb` | Model training notebook |
| `generate_notebook.py` | Notebook generation script |
| `docs/PRISM_slides.md` | Presentation documentation |
| `docs/make_slides.py` | Presentation generation |
| `prism/voice/api.py` | Voice analysis API |
| `prism/voice/prosody.py` | Prosody processing |
| `prism/voice/train.py` | Model training pipeline |
| `reports/eval_voice/evaluate_room_leakage.py` | Room leakage evaluation |
| `tests/voice/test_dataset.py` | Dataset tests |
| `tests/voice/test_pitch.py` | Pitch tests |
| `tests/voice/test_speaker.py` | Speaker tests |
| `tests/voice/test_training.py` | Training tests |

## 4. Model Evaluation

I compared two training configurations:

| Metric | λ = 0.0 | λ = 0.1 |
|---|---:|---:|
| Dry speech macro-F1 | 0.4486 | 0.4274 |
| Wet speech macro-F1 | 0.4033 | 0.4701 |
| Paired latent MSE | 0.278642 | 0.172491 |

The λ = 0.1 configuration showed better wet-speech classification and lower paired latent MSE.

### Room Leakage Evaluation

I also evaluated whether the model retained unwanted information about the recording environment.

| Model | λ = 0.0 | λ = 0.1 |
|---|---:|---:|
| Logistic Regression balanced accuracy | 0.6786 | 0.6071 |
| Random Forest balanced accuracy | 0.6429 | 0.6027 |

The results indicate that λ = 0.1 reduced room-related information, although it did not eliminate it completely.

A small smoke test using four recordings produced three correct predictions. This confirms basic pipeline functionality but should not be treated as a reliable overall accuracy measurement.

## 5. Model and Dataset Requirements

The training notebook uses the RAVDESS dataset.

The trained model and supporting assets are stored separately from the Git repository.

The API expects the following assets under:

`PRISM/.cache/voice/style/`

- `style_encoder_lambda0.1.pt`
- `preprocessor.npz`
- `label_order.json`

The ECAPA speaker model is expected under:

`PRISM/.cache/voice/spkrec-ecapa-voxceleb/`

These model assets and datasets are not included in the Git upload. They must be made available separately when setting up the complete environment.

## 6. How the Team Can Use This Module

For integration, the backend team should:

1. Pull the M2 implementation from the `member2` branch after review and approval.
2. Install the Python dependencies required by the voice module.
3. Obtain the required model assets and place them in the expected cache directories.
4. Import and use the functions exposed by `prism/voice/api.py`.
5. Create a backend endpoint using FastAPI or an equivalent framework.
6. Connect that endpoint to the other PRISM modules.
7. Test the complete pipeline with real speech inputs.

The exact function calls and input requirements should be checked in `prism/voice/api.py`.

## 7. Remaining Work

The following tasks are still required for complete system integration:

- Make the trained model assets available to the integrated environment.
- Connect the Python API to the backend through HTTP endpoints.
- Integrate the voice module with the other team members' components.
- Perform end-to-end testing.
- Further investigate room leakage and improve emotion classification performance.

## 8. GitHub Status

All M2 implementation files have been uploaded to the separate branch:

`member2`

A pull request has been opened against `main` for team review.

The pull request has not been merged. The M2 implementation remains separate from `main` until the team approves integration.

## 9. Final Summary

I developed the voice and style component of PRISM, including emotion recognition, speaker representation, prosody processing, model training, evaluation, and a Python API.

The implementation and tests are available in the `member2` branch. The module is ready for review, with backend connection and full-system integration remaining as the next steps.