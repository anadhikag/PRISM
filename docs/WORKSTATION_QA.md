# PRISM workstation verification

Run Python 3.11 with the CPU setup and approved assets in README.md. Run
`python -m pytest -q tests/integration` and the standard repository checks.
Use synthetic or consented speech in a disposable browser profile.

## Browser regression checklist

1. Start `python app.py`. Verify Analyse and Generate start disabled. Reject a
   subsecond WAV, then upload a valid WAV and check the source player.
2. Analyse. Compare raw text with an edited and confirmed reference. Test a paste,
   multiline replacement, repeated confirmation and whitespace. Raw text must
   stay intact. Only a confirmed reference enables WER.
3. Compare bedroom and cathedral. Check the common analysis duration and full
   playback tails. Also try traffic and forest at different target SNRs and
   nonzero pitch. Check the exploratory warning and the style limitations.
4. Compare the three player downloads with decoded ZIP samples. Separately
   verify the ZIP member hashes against report.json. Independent float WAV
   encodings can have different PEAK timestamps.
5. Keep a second independent browser session open. Reset both variants, clear
   during processing, reload and check for stale players, text and ZIP links.
   Inspect local and session storage before and after. No new Gradio run
   history should be saved. Other application data should remain intact.
6. Deny microphone access and try the upload fallback. With permission, record,
   pause, resume, stop, clear, replace with WAV and paste a reference in one
   action. Check confirmation and repeat in the opposite direction.
7. Review 1440×900, 1366×768, 768×1024 and 390×844. Check the device selector,
   numeric cells, legend, warning and export accordion.

## Retention and hosting

The app disables Gradio run history at launch. The hidden footer alone does not
stop writes. Do not purge browser storage by prefix. Older Gradio launches can
have different app IDs and their prior keys may remain. Use an isolated profile
for sensitive work. Clear invalidates the current take and download link. It
does not erase prior user downloads, browser caches or all server files.

Gradio uses temporary files for inputs and rendered audio. Blocks requests a
cleanup pass every 600 seconds for files older than 3600 seconds. This is not
a deletion deadline. The evidence ZIP is built in memory and delivered as a
data URL. Keep temporary storage private and test cleanup on shutdown and
restart. Session state and queue coordination are process-local. A future
multi-replica deployment needs session affinity or a separate state strategy.
