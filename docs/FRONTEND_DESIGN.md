# Frontend design notes

Branch `frontend`, built on `integration/phase2` (the real content + voice + acoustics
wiring, 208 real tests passing). Only `prism/ui/theme.py`, `prism/ui/styles.css`,
`prism/ui/components.py`, `prism/ui/evidence.py` and a few lines of `prism/ui/layout.py`
(header markup, subtitle, and a divider element between the two variant panels) were
changed. No `elem_id`, callback wiring, or component output order was touched, so every
existing test passes unmodified.

## v2 — pushed further

The first pass was clean but safe. This version adds one real "moment": the dispersion line
under the header described above, bespoke factor icons instead of plain dots, the "vs"
divider between variant panels, a faint grain texture, and tighter restyling of native
Gradio chrome. All additive CSS/markup changes; no wiring touched.

## Design direction

PRISM splits one take into three measured factors (content, speaker/style, acoustics) —
the way a glass prism splits white light into bands. That's the one chromatic idea in the
interface: a signal-teal / speaker-blue / style-violet / background-amber coding, used only
where it carries meaning. A thin dispersion line under the header makes this literal: the
brand mark's "light" visibly splits into the four factor colors before the page settles into
its calm, dark instrument-panel register for the rest of the workflow — grounded in what the
product actually does to a take, not a decorative flourish.

Each factor card has a small bespoke icon instead of a plain colored dot (lines for
transcript, a radiating mark for speaker identity, a waveform glyph for style, a room
outline for background), and the two variant panels sit either side of a connecting "vs"
divider, since a controlled comparison between exactly two things is literally what that
section does.

Typography: Space Grotesk for headings/brand, IBM Plex Sans for body text, IBM Plex Mono for
every measured number and data label. Panels differ by role instead of sharing one identical
card style — factor and variant cards get a colored top border matching their category; the
metrics table and score cards stay quieter. A faint grain texture over the page adds depth
without weight. Native Gradio chrome (the upload dropzone, dropdowns, slider thumbs) was
restyled to match the rest of the system rather than reading as Gradio's defaults.

Motion is limited to real state changes — the comparison section settles into place when new
results actually appear, not on hover. `prefers-reduced-motion` is respected throughout.

## Verified

- `scripts/preflight.py` and the full test suite pass (208 passed, 18 skipped — pre-existing
  skips, tied to optional model downloads and platform-specific paths, not this change).
- `prism.ui.layout.build()` and `prism.ui.theme.theme()` both run clean.
- Rendered and screenshotted the live app (Playwright against the real Gradio server) at
  desktop width, empty-state, after each design pass.

## Not verified here

Real end-to-end inference (upload → Analyse → Generate variants with actual Whisper/ECAPA/
acoustics output) could not be exercised in this environment: Hugging Face Hub, where the
Whisper and ECAPA weights are hosted, is not reachable from this sandbox's network allowlist.
The empty/pending states render correctly and match the existing, already-tested callback
contracts, but someone with model access should click through a real take before this ships —
specifically the pitch-contour SVG, the WER alignment highlighting, and the evidence-ZIP
download link at real content widths.
