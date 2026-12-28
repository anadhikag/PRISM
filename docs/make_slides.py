"""Generate docs/PRISM.pptx from Member 2 slide content.

Run locally:
    python -m pip install python-pptx
    python docs/make_slides.py
"""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]
NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x54, 0x95)
GRAY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_title_slide(title, subtitle):
    slide = prs.slides.add_slide(BLANK)
    bg = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)  # 1 = rectangle
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tf = slide.shapes.add_textbox(
        Inches(0.5), Inches(2.2), Inches(12.3), Inches(3.0)
    ).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = 1  # center
    r = p.add_run()
    r.text = title
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.alignment = 1
    r2 = p2.add_run()
    r2.text = subtitle
    r2.font.size = Pt(18)
    r2.font.color.rgb = RGBColor(0xBD, 0xD0, 0xEE)
    return slide


def add_content_slide(title, bullets, footer=None):
    slide = prs.slides.add_slide(BLANK)
    # Title bar
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.9))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    tf = bar.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(28)
    r.font.bold = True
    r.font.color.rgb = WHITE

    # Body
    body = slide.shapes.add_textbox(
        Inches(0.5), Inches(1.2), Inches(12.3), Inches(5.8)
    ).text_frame
    body.word_wrap = True
    first = True
    for bullet in bullets:
        if first:
            p = body.paragraphs[0]
            first = False
        else:
            p = body.add_paragraph()
        p.level = bullet.get("level", 0)
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = bullet["text"]
        r.font.size = Pt(16 if bullet.get("level", 0) == 0 else 14)
        r.font.color.rgb = RGBColor(0x26, 0x26, 0x26)
        if bullet.get("bold"):
            r.font.bold = True
            r.font.color.rgb = NAVY

    if footer:
        ft = slide.shapes.add_textbox(
            Inches(0.5), Inches(6.9), Inches(12.3), Inches(0.5)
        ).text_frame
        ftp = ft.paragraphs[0]
        ftr = ftp.add_run()
        ftr.text = footer
        ftr.font.size = Pt(10)
        ftr.font.color.rgb = GRAY

    return slide


# Slide 1: Title
add_title_slide(
    "PRISM Round 02 — Member 2",
    "Speaker, Pitch and Paired Learning\nVoice Module Implementation\nPRISM Project • Voice Module (Member 2)",
)

# Slide 2: Research Problem
add_content_slide(
    "Research Problem and Motivation",
    [
        {
            "text": "Problem: Can a style encoder separate expressive style (emotion, prosody) from environmental leakage (room, recording conditions)?",
            "bold": True,
        },
        {
            "text": "Room reverb and background noise leak into learned style representations — we need environment-invariant style codes.",
            "level": 1,
        },
        {
            "text": "Approach: Train two encoders differing ONLY in consistency-loss coefficient λ:",
            "level": 1,
        },
        {"text": "Model A: λ = 0 (baseline, classification only)", "level": 2},
        {"text": "Model B: λ = 0.1 (paired consistency between dry and wet views)", "level": 2},
        {
            "text": "Research question: Can paired consistency loss reduce room leakage while preserving emotion recognition?",
            "bold": True,
        },
        {
            "text": "Dataset: RAVDESS (Audio_Speech_Actors_01-24.zip), emotion codes 01/03/04/05 (neutral/happy/sad/angry).",
            "level": 1,
        },
        {
            "text": "Actor split (no overlap): Train 01–16, Validation 17–20, Testing 21–24.",
            "level": 1,
        },
    ],
    footer="Member 2 • Voice Module • PRISM Round 02",
)

# Slide 3: ECAPA
add_content_slide(
    "ECAPA Speaker Identification",
    [
        {"text": "Model: speechbrain/spkrec-ecapa-voxceleb in eval mode, CPU.", "bold": True},
        {"text": "Pipeline speaker(x) -> dict:", "level": 1},
        {
            "text": "1. Load ECAPA once per process (weights cached under .cache/voice/)",
            "level": 2,
        },
        {"text": "2. Input: contiguous mono float32 at 16 kHz, shape (N,)", "level": 2},
        {"text": "3. Convert to tensor [1, N]", "level": 2},
        {"text": "4. encode_batch() → flatten → exactly 192 float32 values", "level": 2},
        {"text": "5. L2-normalize → unit vector", "level": 2},
        {"text": '6. Return {"vector": ndarray}', "level": 2},
        {"text": "Verification:", "level": 1},
        {"text": "Embedding dimension = 192 ✓", "level": 2},
        {"text": "All values finite ✓", "level": 2},
        {"text": "L2 norm within 1e-4 of 1 ✓", "level": 2},
        {"text": "Self-cosine similarity > 0.999 ✓", "level": 2},
        {"text": "Same-speaker vs different-speaker comparison ✓", "level": 2},
        {
            "text": "Error handling: missing weights → MissingWeights (RuntimeError); invalid audio → ValueError.",
            "level": 1,
        },
    ],
    footer="Member 2 • Voice Module • PRISM Round 02",
)

# Slide 4: WORLD
add_content_slide(
    "WORLD Pitch Analysis and Modification",
    [
        {"text": "Analysis — style(x) -> dict:", "bold": True},
        {"text": "pyworld.dio() → pitch track, stonemask() → refinement", "level": 1},
        {"text": "cheaptrick() → spectral envelope, d4c() → aperiodicity", "level": 1},
        {"text": "Float64 audio, 10 ms frame period", "level": 1},
        {
            "text": "Returns: median voiced F0, frame RMS dBFS, duration, pitch track (Hz or None per frame), emotion=None",
            "level": 1,
        },
        {"text": "", "level": 1},
        {"text": "Modification — modify(x, *, semitones=0.0) -> ndarray:", "bold": True},
        {"text": "Extract F0 with WORLD", "level": 1},
        {
            "text": "Apply F0_new = F0_original × 2^(semitones/12) to voiced frames only",
            "level": 1,
        },
        {"text": "Preserve unvoiced frames (F0 = 0 unchanged)", "level": 1},
        {
            "text": "Resynthesize with WORLD using original spectral envelope and aperiodicity",
            "level": 1,
        },
        {"text": "Trim/pad to original length, peak-limit to [-1, 1]", "level": 1},
        {
            "text": "Zero semitones = bit-identical bypass (returns x.copy())",
            "bold": True,
            "level": 1,
        },
    ],
    footer="Member 2 • Voice Module • PRISM Round 02",
)

# Slide 5: Dataset + Architecture
add_content_slide(
    "RAVDESS Dataset and Style Encoder Architecture",
    [
        {"text": "Dataset preparation:", "bold": True},
        {
            "text": "Filename: modality-vocal_channel-emotion-intensity-statement-repetition-actor",
            "level": 1,
        },
        {"text": "Kept emotion codes: 01 neutral, 03 happy, 04 sad, 05 angry", "level": 1},
        {"text": "Actor split: Train 01–16, Val 17–20, Test 21–24 (no overlap)", "level": 1},
        {
            "text": "Paired augmentation: dry + wet (0.35 s or 1.8 s decay, balanced per label)",
            "level": 1,
        },
        {
            "text": "Wet trimmed to source length; deterministic disjoint seeds per recording/decay",
            "level": 1,
        },
        {"text": "", "level": 1},
        {"text": "Style features (exactly 10 dimensions):", "bold": True},
        {"text": "0-5: Mean/Std/P10/P90/Max/Min of voiced log F0", "level": 1},
        {"text": "6-7: Mean/Std of frame log RMS", "level": 1},
        {"text": "8: Voiced fraction", "level": 1},
        {"text": "9: Duration (seconds)", "level": 1},
        {"text": "", "level": 1},
        {
            "text": "Preprocessing: Median imputation + standardization, fit on training data only.",
            "level": 1,
        },
        {
            "text": "Architecture: 10 → Linear(16) → ReLU → Linear(8) [style code z] → Linear(4) [emotion logits]",
            "bold": True,
        },
    ],
    footer="Member 2 • Voice Module • PRISM Round 02",
)

# Slide 6: Training
add_content_slide(
    "Baseline vs Paired Consistency Training",
    [
        {"text": "Training setup (identical except λ):", "bold": True},
        {
            "text": "Seed 42, same model initialization, Adam lr=0.001, batch 32 pairs, max 30 epochs",
            "level": 1,
        },
        {"text": "Class-weighted cross-entropy, averaged across dry and wet views", "level": 1},
        {"text": "Consistency loss: λ × mean((z_dry − z_wet)²)", "level": 1},
        {"text": "Checkpoint selection: validation macro-F1", "level": 1},
        {"text": "", "level": 1},
        {"text": "Loss: L = L_classification + λ × mean((z_dry − z_wet)²)", "bold": True},
        {"text": "", "level": 1},
        {"text": "| Model | λ | Consistency loss |", "level": 1},
        {"text": "| A (baseline) | 0.0 | None (classification only) |", "level": 1},
        {"text": "| B (paired) | 0.1 | Encourages z_dry ≈ z_wet |", "level": 1},
        {"text": "", "level": 1},
        {"text": "Why paired consistency is useful:", "level": 1},
        {
            "text": "Encourages similar style codes for the same utterance under different acoustic conditions",
            "level": 2,
        },
        {
            "text": "Reduces room/environment information leaking into the style code",
            "level": 2,
        },
        {"text": "Preserves emotion information through the classification loss", "level": 2},
        {
            "text": "Do not claim the paired model performs better without experimental evidence.",
            "bold": True,
        },
    ],
    footer="Member 2 • Voice Module • PRISM Round 02",
)

# Slide 7: Results / Limitations
add_content_slide(
    "Experimental Results, Limitations, Conclusions",
    [
        {"text": "Results (from training and evaluation):", "bold": True},
        {"text": "| Metric | λ = 0.0 | λ = 0.1 |", "level": 1},
        {"text": "| Val macro-F1 | (from training) | (from training) |", "level": 1},
        {"text": "| Dry/wet balanced accuracy (LR) | (from eval) | (from eval) |", "level": 1},
        {"text": "| Dry/wet balanced accuracy (RF) | (from eval) | (from eval) |", "level": 1},
        {"text": "| Dry emotion macro-F1 | (from eval) | (from eval) |", "level": 1},
        {"text": "| Wet emotion macro-F1 | (from eval) | (from eval) |", "level": 1},
        {"text": "| Paired style-code distance | (from eval) | (from eval) |", "level": 1},
        {"text": "", "level": 1},
        {"text": "Key questions:", "level": 1},
        {
            "text": "Did room leakage decrease? → Compare balanced accuracy (chance = 50%)",
            "level": 2,
        },
        {
            "text": "Was emotion preserved? → Compare dry/wet emotion macro-F1 (flag drops > 0.02)",
            "level": 2,
        },
        {
            "text": "Paired style-code distance → lower means more consistent across dry/wet",
            "level": 2,
        },
        {"text": "", "level": 1},
        {"text": "Limitations:", "bold": True},
        {"text": "Emotion inference returns None (no classifier per spec)", "level": 1},
        {
            "text": "ECAPA weights must be downloaded separately (python -m prism.voice.fetch)",
            "level": 1,
        },
        {
            "text": "RAVDESS dataset required for training; not included in repository",
            "level": 1,
        },
        {"text": "CPU only, ~8 GB RAM target", "level": 1},
    ],
    footer="Member 2 • Voice Module • PRISM Round 02",
)

prs.save("docs/PRISM.pptx")
print("Saved docs/PRISM.pptx with", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
