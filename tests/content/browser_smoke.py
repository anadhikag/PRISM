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


def check_zip(path, source, raw, draft):
    with ZipFile(path) as z:
        assert sorted(z.namelist()) == ["report.json", "source.wav"]
        data = z.read("source.wav")
        report = json.loads(z.read("report.json"))
    clip = report["clips"]["source"]
    assert report["missing"] == ["A", "B"] and report["reference"]["confirmed"]
    assert report["reference"]["text"] == draft and clip["transcript"] == raw
    assert clip["asr"]["revision"] == BASE_REVISION
    assert hashlib.sha256(data).hexdigest() == clip["sha256"]
    assert sf.info(BytesIO(data)).subtype == "FLOAT"
    x, rate = sf.read(BytesIO(data), dtype="float32")
    assert rate == 16000 and x.tobytes() == load_wav(source).tobytes()
    print("ZIP hash, WAV, revision and transcript verified", len(x), flush=True)
    return clip["evaluation"]["wer"]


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
            run(browser, sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
