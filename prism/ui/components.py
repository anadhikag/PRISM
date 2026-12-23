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


def factor(title, accent, labels):
    fields = "".join(f"<div><dt>{escape(label)}</dt><dd>—</dd></div>" for label in labels)
    return gr.HTML(
        f'<div class="factor" style="--tone:{accent}"><h3>{title}</h3><dl>{fields}</dl></div>'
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
        s = gr.Slider(*config.SNR_RANGE, value=snr, step=1, label="SNR · dB", interactive=True)
        p = gr.Slider(
            *config.PITCH_RANGE,
            value=pitch,
            step=0.5,
            label="Pitch · semitones",
            interactive=True,
        )
        controls = [r, n, s, p]
        button.click(lambda: callbacks.reset(index), outputs=controls, queue=False)
        return controls


def player(label):
    return gr.Audio(label=label, interactive=False, type="filepath", buttons=[], min_width=250)


def comparison():
    rows = "".join(
        f'<tr><th scope="row">{metric}</th><td>—</td><td>—</td></tr>'
        for metric in (
            "Transcript differences",
            "Word error rate",
            "Speaker cosine similarity",
            "Pitch drift",
            "Estimated room",
        )
    )
    gr.HTML(
        f'<table class="metrics"><thead><tr><th>Measurement</th><th>Variant A</th><th>Variant B</th></tr></thead><tbody>{rows}</tbody></table>'
    )
