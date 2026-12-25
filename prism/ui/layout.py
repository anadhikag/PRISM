"""Construct a new Gradio view without starting a server."""

import gradio as gr

from prism.content import api
from prism.ui import callbacks as cb
from prism.ui import components as ui
from prism.ui import evidence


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
        <div><h1>PRISM</h1><p>Controlled speech editing</p></div><span>Development · Phase 1B</span></header>""")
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
                raw = gr.Textbox(
                    label=f"Raw ASR · {api.metadata()['model']}",
                    interactive=False,
                    lines=2,
                    elem_id="raw",
                )
                reference = gr.Textbox(
                    label="Reference text",
                    elem_id="draft",
                    placeholder="Enter the spoken words",
                    interactive=True,
                    lines=2,
                )
                state = gr.Markdown("Unverified reference", elem_id="verification")
                confirm = gr.Button("Confirm reference", interactive=False, size="sm")
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Speaker", "#90bfff", ["Voice reference", "Cosine similarity"])
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Style", "#c6a2ff", ["Pitch", "Energy", "Duration", "Emotion"])
                gr.HTML('<div class="contour">Pitch contour pending</div>')
            with gr.Column(min_width=205, elem_classes=["panel"]):
                ui.factor("Background", "#ffbd81", ["Estimated room", "Scene", "SNR", "RT60"])
        ui.section("03", "Controlled edits", "Vary one control for a scored comparison")
        with gr.Row():
            controls = [ui.variant(0), ui.variant(1)]
        generate = gr.Button("Generate variants", variant="primary")
        feedback = gr.Markdown("Voice and acoustic editing are unavailable.")
        ui.section("04", "Comparison", "Both variants start from the same take")
        with gr.Row():
            original, a, b = [
                ui.player(label) for label in ("Source", "Variant A", "Variant B")
            ]
        gr.Markdown(
            "WER measures word edits between the confirmed reference and recognized speech."
        )
        scores = gr.HTML(evidence.comparison(cb.Take()), elem_id="comparison")
        ui.comparison()
        with gr.Accordion("Research results and export", open=False):
            scope = gr.Markdown("No source")
            with gr.Row():
                export = gr.Button("Prepare evidence ZIP", interactive=False)
                link = gr.HTML("", elem_id="download")
        replace.upload(lambda path: path, replace, source, queue=False)
        clear.click(lambda: None, outputs=source, queue=False)
        take = gr.State(cb.Take())
        token = gr.Textbox(visible=False)
        details = [state, scores, confirm, export, scope, link]
        source.change(
            cb.load_source,
            [source, take],
            [original, reference, status, a, b, raw, token, *details],
            queue=False,
            show_progress="hidden",
        )
        analyse.click(lambda: "", outputs=link, queue=False)
        analyse.click(
            cb.analyse_take,
            [source, take, reference],
            [raw, reference, status],
            trigger_mode="multiple",
            concurrency_limit=1,
            show_progress="full",
            show_progress_on=[raw],
        ).then(cb.refresh, take, details, queue=False, show_progress="hidden")
        inputs = [take, token, reference]
        reference.change(
            cb.edit,
            inputs,
            details,
            trigger_mode="always_last",
            show_progress="hidden",
            concurrency_id="reference",
            concurrency_limit=1,
        )
        confirm.click(
            cb.confirm_reference,
            inputs,
            details,
            show_progress="hidden",
            concurrency_id="reference",
            concurrency_limit=1,
        )
        export.click(cb.download, inputs, link, concurrency_id="reference", concurrency_limit=1)
        for fields, player, key in zip(controls, [a, b], "AB", strict=True):
            gr.on(
                [field.change for field in fields],
                lambda session, run, letter=key: cb.settings_changed(session, run, letter),
                [take, token],
                [player, *details],
                show_progress="hidden",
                queue=False,
            )
        generate.click(cb.unavailable, source, feedback, queue=False)
    return demo
