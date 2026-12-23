"""Workstation palette and native Gradio styling."""

from pathlib import Path

import gradio as gr

CSS = Path(__file__).with_name("styles.css")


def theme():
    base = gr.themes.Base(
        primary_hue="cyan",
        neutral_hue="slate",
        font=["Segoe UI", "Arial", "sans-serif"],
        font_mono=["Consolas", "monospace"],
    )
    colors = dict(
        body_background_fill="#0a101a",
        body_text_color="#edf4ff",
        body_text_color_subdued="#a7b7ce",
        background_fill_primary="#111c2b",
        background_fill_secondary="#182537",
        block_background_fill="#111c2b",
        block_label_background_fill="#111c2b",
        block_label_text_color="#ccd8e9",
        block_title_text_color="#edf4ff",
        border_color_primary="#29394e",
        border_color_accent="#59dfd2",
        input_background_fill="#0b1421",
        input_border_color="#33465e",
        button_primary_background_fill="#68e5d4",
        button_primary_background_fill_hover="#91f3e3",
        button_primary_text_color="#071920",
        button_secondary_background_fill="#203147",
        button_secondary_background_fill_hover="#2e4660",
        button_secondary_text_color="#e1edfa",
    )
    return base.set(**colors, **{k + "_dark": v for k, v in colors.items()})
