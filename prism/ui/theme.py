"""Workstation palette and native Gradio styling.

PRISM splits one take into three measured factors (content, speaker/style, acoustics),
the way a glass prism splits white light into bands. That split is the one chromatic
idea in this interface — a signal-teal / speaker-blue / style-violet / background-amber
coding, used only where it carries meaning. Everything around it stays a quiet, precise
dark surface: closer to a lab instrument than a marketing page.
"""

from pathlib import Path

import gradio as gr

CSS = Path(__file__).with_name("styles.css")

DISPLAY_FONT = ["Space Grotesk", "Segoe UI", "sans-serif"]
BODY_FONT = ["IBM Plex Sans", "Segoe UI", "Arial", "sans-serif"]
MONO_FONT = ["IBM Plex Mono", "Consolas", "monospace"]


def theme():
    base = gr.themes.Base(
        primary_hue="cyan",
        neutral_hue="slate",
        font=BODY_FONT,
        font_mono=MONO_FONT,
    )
    colors = dict(
        body_background_fill="#07090f",
        body_text_color="#eef3fb",
        body_text_color_subdued="#8fa0ba",
        background_fill_primary="#0e1420",
        background_fill_secondary="#141c2b",
        block_background_fill="#0e1420",
        block_label_background_fill="#0e1420",
        block_label_text_color="#aebbd2",
        block_title_text_color="#eef3fb",
        border_color_primary="#1f2b40",
        border_color_accent="#5fe3d3",
        input_background_fill="#0a0f19",
        input_border_color="#263150",
        button_primary_background_fill="#5fe3d3",
        button_primary_background_fill_hover="#86eee2",
        button_primary_text_color="#061815",
        button_secondary_background_fill="#182338",
        button_secondary_background_fill_hover="#232f47",
        button_secondary_text_color="#dbe6f7",
    )
    return base.set(**colors, **{k + "_dark": v for k, v in colors.items()})
