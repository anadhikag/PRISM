"""Opt-in localhost check. Supply two consented WAVs. No recordings are saved in the repo."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf
from playwright.sync_api import expect, sync_playwright

from prism.content.audio import load_wav
from prism.content.fetch import BASE_REVISION


def check_zip(path, source, raw, draft, *, confirmed=True):
    with ZipFile(path) as z:
        assert sorted(z.namelist()) == ["report.json", "source.wav"]
        data = z.read("source.wav")
        report = json.loads(z.read("report.json"))
    clip = report["clips"]["source"]
    assert report["missing"] == ["A", "B"] and report["reference"]["confirmed"] is confirmed
    assert report["reference"]["text"] == draft and clip["transcript"] == raw
    assert clip["asr"]["revision"] == BASE_REVISION
    assert hashlib.sha256(data).hexdigest() == clip["sha256"]
    assert sf.info(BytesIO(data)).subtype == "FLOAT"
    x, rate = sf.read(BytesIO(data), dtype="float32")
    assert rate == 16000 and x.tobytes() == load_wav(source).tobytes()
    print("ZIP hash, WAV, revision and transcript verified", len(x), flush=True)
    return clip["evaluation"]["wer"]


def repeat(browser, url, first, second):
    """Exercise actual queued requests in two independent browser contexts."""
    from prism.ui.callbacks import PENDING, READY

    expect.set_options(timeout=90000)
    a, b = browser.new_page(), browser.new_page()
    for page in (a, b):
        page.set_default_timeout(90000)
        page.goto(url)
        page.get_by_text("Research results and export", exact=True).first.click()

    def click(page, name):
        page.get_by_role("button", name=name, exact=True).first.click()

    def upload(page, path, replace=False):
        files = page.locator("input[type=file]")
        (files.last if replace else files.first).set_input_files(path)
        expect(page.locator("#status textarea")).to_have_value(PENDING)
        expect(page.locator("#draft textarea")).to_have_value("")
        expect(page.locator(".zip-link")).to_have_count(0)

    def finish(page):
        expect(page.locator("#status textarea")).to_have_value("Analysis complete.")
        text = page.locator("#raw textarea").input_value()
        assert text
        expect(page.locator("#draft textarea")).to_have_value(text)
        return text

    def download(page, path, text, confirmed):
        link = page.locator(".zip-link")
        old = link.get_attribute("download") if link.count() else None
        click(page, "Prepare evidence ZIP")
        expect(link).to_be_visible()
        if old:
            expect(link).not_to_have_attribute("download", old)
        with page.expect_download() as result:
            link.click()
        assert check_zip(result.value.path(), path, text, text, confirmed=confirmed) == (
            0 if confirmed else None
        )
        with ZipFile(result.value.path()) as z:
            return json.loads(z.read("report.json"))["run_id"]

    known = {}
    runs = set()
    for i in range(10):
        path = (first, second)[i % 2]
        upload(a, path, i > 0)
        click(a, "Analyse")
        text = finish(a)
        assert known.setdefault(path, text) == text
        if i >= 5:
            run = download(a, path, text, False)
            assert run not in runs
            runs.add(run)
        print("Cycle", i + 1, flush=True)
    assert known[first] != known[second]
    upload(a, first, True)
    upload(b, second)
    click(a, "Analyse")
    click(b, "Analyse")
    assert finish(a) == known[first] and finish(b) == known[second]
    for _ in range(2):
        click(a, "Confirm reference")
        expect(a.locator("#verification")).to_contain_text("Reference confirmed")
    left = download(a, first, known[first], True)
    assert left == download(a, first, known[first], True)
    assert left != download(b, second, known[second], False)
    a.locator(".variant-A input[type=range]").last.press("ArrowRight")
    expect(a.locator(".zip-link")).to_have_count(0)
    expect(b.locator(".zip-link")).to_be_visible()
    click(a, "Reset A")
    click(b, "Analyse")
    b.wait_for_timeout(350)
    click(b, "Clear source")
    expect(b.locator("#status textarea")).to_have_value(READY)
    click(a, "Analyse")
    # The queue serializes analyses. Wait for the following request to finish.
    expect(a.locator("#raw .progress-level")).to_have_count(0)
    a.wait_for_timeout(6000)
    expect(b.locator("#raw textarea")).to_have_value("")
    expect(b.locator("#draft textarea")).to_have_value("")
    expect(b.locator(".zip-link")).to_have_count(0)
    expect(a.locator("#raw textarea")).to_have_value(known[first])
    print("Independent queues, downloads, controls and removal verified", flush=True)


def run(browser, url, first, second):
    page = browser.new_page(viewport=dict(width=1250, height=900))
    page.set_default_timeout(60000)
    expect.set_options(timeout=60000)
    page.on("pageerror", lambda err: print("Page error", err.name, flush=True))
    page.goto(url)

    def click(label):
        page.get_by_role("button", name=label, exact=True).first.click()

    def upload(path, replace=False):
        inputs = page.locator("input[type=file]")
        (inputs.last if replace else inputs.first).set_input_files(path)
        expect(page.locator("#status textarea")).to_have_value(
            "Ready to analyse. Voice, background and editing are unavailable."
        )

    raw = page.locator("#raw textarea")
    draft = page.locator("#draft textarea")
    state = page.locator("#verification")
    scores = page.locator("#comparison")
    link = page.locator(".zip-link")
    page.get_by_text("Speech factors").wait_for()
    assert page.evaluate("document.documentElement.scrollWidth") <= 1250
    expect(page.get_by_text("Raw ASR · base.en", exact=False).first).to_be_visible()
    upload(first)
    click("Analyse")
    expect(raw).not_to_have_value("")
    text = raw.input_value()
    expect(draft).to_have_value(text)
    expect(state).to_contain_text("Unverified")
    expect(scores).to_contain_text("Confirm the reference")
    print("Desktop real base.en, unverified", flush=True)
    edited = "extra " + text
    draft.fill(edited)
    expect(state).to_contain_text("edited")
    click("Confirm reference")
    expect(state).to_contain_text("Reference confirmed")
    expect(scores.locator("del")).to_contain_text("extra")
    draft.fill(edited + " again")
    expect(state).to_contain_text("edited")
    expect(scores.locator("strong")).to_have_count(0)
    click("Confirm reference")
    expect(state).to_contain_text("Reference confirmed")
    page.get_by_text("Research results and export", exact=True).first.click()
    click("Prepare evidence ZIP")
    expect(link).to_be_visible()
    with page.expect_download() as result:
        link.click()
    wer = check_zip(result.value.path(), first, text, edited + " again")
    expect(scores).to_contain_text(f"WER {wer:.2%}")
    print("Confirmation, highlights, invalidation, download, WER verified", flush=True)
    click("Analyse")
    expect(link).to_have_count(0)
    expect(page.locator("#raw .progress-level")).to_have_count(0)
    page.wait_for_timeout(6500)
    expect(state).to_contain_text("Reference confirmed")
    expect(draft).to_have_value(edited + " again")
    expect(scores).to_contain_text(f"WER {wer:.2%}")
    click("Prepare evidence ZIP")
    expect(link).to_be_visible()
    other = browser.new_page(viewport=dict(width=390, height=820))
    other.goto(url)
    other.get_by_text("Speech factors").wait_for()
    expect(other.locator("#draft textarea")).to_have_value("")
    expect(other.locator(".zip-link")).to_have_count(0)
    other.locator("input[type=file]").first.set_input_files(second)
    expect(other.locator("#status textarea")).to_have_value(
        "Ready to analyse. Voice, background and editing are unavailable."
    )
    other.get_by_role("button", name="Analyse", exact=True).click()
    expect(other.locator("#raw textarea")).not_to_have_value("")
    other.get_by_role("button", name="Confirm reference", exact=True).click()
    expect(other.locator("#comparison")).to_contain_text("WER 0.00%")
    assert other.evaluate("document.documentElement.scrollWidth") <= 390
    expect(draft).to_have_value(edited + " again")
    expect(link).to_be_visible()
    print("Reanalysis, separate sessions and mobile verified", flush=True)
    upload(second, True)
    expect(raw).to_have_value("")
    expect(draft).to_have_value("")
    expect(state).to_contain_text("Unverified")
    expect(scores.locator("strong")).to_have_count(0)
    expect(link).to_have_count(0)
    click("Analyse")
    page.wait_for_timeout(350)
    upload(first, True)
    page.wait_for_timeout(6000)
    expect(raw).to_have_value("")
    click("Analyse")
    expect(raw).to_have_value(text)
    click("Clear source")
    expect(raw).to_have_value("")
    expect(draft).to_have_value("")
    print("Replacement, rapid replacement, removal passed", flush=True)


if __name__ == "__main__":
    with sync_playwright() as pw:
        with pw.chromium.launch(channel="chrome") as browser:
            check = repeat if "--repeat" in sys.argv else run
            check(browser, sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
