"""Reusable workstation controls."""

from html import escape

import gradio as gr

import config
import contracts
from prism.ui import callbacks


def section(number, title, detail):
    gr.HTML(
        f'<div class="section"><span>{number}</span><h2>{title}</h2><small>{detail}</small></div>'
    )


ICONS = {
    "Content": '<path d="M2 3h10M2 7h7M2 11h9" stroke-linecap="round"/>',
    "Speaker": '<circle cx="7" cy="7" r="2"/><path d="M7 1.5v2M7 10.5v2M1.5 7h2M10.5 7h2" stroke-linecap="round"/>',
    "Style": '<path d="M1 7h2l1.3-4 2.4 8L8.5 5l1 2H13" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "Background": '<path d="M2 6.2 7 2l5 4.2V12H2z" fill="none" stroke-linejoin="round"/>',
}


def glyph(title):
    body = ICONS.get(title)
    return (
        f'<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" '
        f'stroke-width="1.3" aria-hidden="true">{body}</svg>'
        if body
        else ""
    )


def factor(title, accent, labels):
    fields = "".join(f"<div><dt>{escape(label)}</dt><dd>—</dd></div>" for label in labels)
    return gr.HTML(
        f'<div class="factor" style="--tone:{accent}"><h3>{glyph(title)}{title}</h3><dl>{fields}</dl></div>'
    )


def snr_state(noise):
    active = noise in ("traffic", "forest")
    return gr.update(
        interactive=active,
        label="Target SNR · dB" if active else "Target SNR · inactive (no noise)",
    )


def variant(index):
    room, noise, snr, pitch = callbacks.reset(index)
    letter = "AB"[index]
    with gr.Column(min_width=300, elem_classes=["panel", "variant", f"variant-{letter}"]):
        with gr.Row(equal_height=True):
            gr.HTML(f'<h3 class="variant-title">Variant {letter}</h3>', scale=3)
            button = gr.Button(f"Reset {letter}", size="sm", min_width=90)
        with gr.Row():
            r = gr.Dropdown(
                [(v.title(), v) for v in contracts.ROOMS],
                value=room,
                label="Room",
                interactive=True,
                min_width=120,
            )
            n = gr.Dropdown(
                [(v.title(), v) for v in contracts.NOISES],
                value=noise,
                label="Background",
                interactive=True,
                min_width=120,
            )
        s = gr.Slider(
            *config.SNR_RANGE,
            value=snr,
            step=1,
            label="Target SNR · inactive (no noise)",
            interactive=False,
        )
        p = gr.Slider(
            *config.PITCH_RANGE,
            value=pitch,
            step=0.5,
            label="Pitch · semitones",
            interactive=True,
        )
        n.change(
            snr_state, n, s, queue=False, show_progress="hidden", trigger_mode="always_last"
        )
        controls = [r, n, s, p]
        return controls, button


def player(label):
    return gr.Audio(
        label=label, interactive=False, type="filepath", buttons=["download"], min_width=250
    )


def comparison():
    from prism.ui.evidence import metrics

    gr.HTML(metrics(callbacks.Take()))
