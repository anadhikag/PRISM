"""Construct a new Gradio view without starting a server."""

import gradio as gr

from prism.ui import callbacks as cb
from prism.ui import components as ui


def build():
    with gr.Blocks(
        title="PRISM · Speech workstation",
        fill_width=True,
        analytics_enabled=False,
        delete_cache=(600, 3600),
    ) as demo:
        gr.HTML("""<header id="brand"><svg width="56" height="50" viewBox="0 0 56 50" aria-hidden="true">
        <path d="M2 44L25 4L48 44Z" fill="none" stroke="#72e8da" stroke-width="3"/>
        <path d="M12 44L30 13L48 44Z" fill="none" stroke="#88abff" stroke-width="3"/>
        <path d="M22 44L35 22L48 44Z" fill="none" stroke="#da9bf8" stroke-width="3"/></svg>
        <div><h1>PRISM</h1><p>Controlled speech editing</p></div><span>Development · Phase 1A</span></header>""")
        ui.section("01", "Source audio", "WAV · 1–10 seconds · Use a quiet recording")
        with gr.Row(equal_height=True):
            source = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                format="wav",
                interactive=True,
                editable=False,
                show_label=False,
                label="Source recording",
                buttons=[],
                scale=4,
            )
            with gr.Column(min_width=185):
                analyse = gr.Button("Analyse", variant="primary")
                replace = gr.UploadButton("Replace WAV", file_types=[".wav"])
                clear = gr.Button("Clear source")
        status = gr.Textbox(
            value=cb.READY,
            show_label=False,
            interactive=False,
            container=False,
            elem_id="status",
        )
        ui.section("02", "Speech factors", "Speaker, style and background unavailable")
        with gr.Row(equal_height=True):
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Content", "#67e6d3", [])
                raw = gr.Textbox(label="Transcript · raw ASR", interactive=False, lines=2)
                reference = gr.Textbox(
                    label="Reference text · editable, unverified",
                    placeholder="Enter the spoken words",
                    interactive=True,
                    lines=2,
                )
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Speaker", "#90bfff", ["Voice reference", "Cosine similarity"])
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Style", "#c6a2ff", ["Pitch", "Energy", "Duration", "Emotion"])
                gr.HTML('<div class="contour">Pitch contour pending</div>')
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Background", "#ffbd81", ["Estimated room", "Scene", "SNR", "RT60"])
        ui.section("03", "Controlled edits", "Vary one control for a scored comparison")
        with gr.Row():
            ui.variant(0)
            ui.variant(1)
        generate = gr.Button("Generate variants", variant="primary")
        feedback = gr.Markdown("Editing is unavailable in Phase 1A.")
        ui.section("04", "Comparison", "Both variants start from the same take")
        with gr.Row():
            original, a, b = [
                ui.player(label) for label in ("Source", "Variant A", "Variant B")
            ]
        ui.comparison()
        with gr.Accordion("Research results and export", open=False):
            gr.Markdown("Held-out results and exports are pending.")
            with gr.Row():
                gr.DownloadButton("Download report", interactive=False)
                gr.DownloadButton("Download audio and results ZIP", interactive=False)
        replace.upload(lambda path: path, replace, source, queue=False)
        clear.click(lambda: None, outputs=source, queue=False)
        take = gr.State(cb.Take())
        source.change(
            cb.change_source,
            [source, take],
            [original, reference, status, a, b, raw],
            queue=False,
            show_progress="hidden",
        )
        analyse.click(
            cb.analyse_take,
            [source, take, reference],
            [raw, reference, status],
            trigger_mode="multiple",
            concurrency_limit=1,
            show_progress="full",
            show_progress_on=[raw],
        )
        generate.click(cb.unavailable, source, feedback, queue=False)
    return demo
