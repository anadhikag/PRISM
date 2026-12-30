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
        gr.HTML("""<header id="brand">
        <svg id="beam" width="100%" height="56" viewBox="0 0 640 56" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="ray-t" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#5fe3d3" stop-opacity=".6"/><stop offset="1" stop-color="#5fe3d3" stop-opacity="0"/></linearGradient>
            <linearGradient id="ray-b" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#7fa6ff" stop-opacity=".55"/><stop offset="1" stop-color="#7fa6ff" stop-opacity="0"/></linearGradient>
            <linearGradient id="ray-v" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#c6a2ff" stop-opacity=".55"/><stop offset="1" stop-color="#c6a2ff" stop-opacity="0"/></linearGradient>
            <linearGradient id="ray-a" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#f3b06a" stop-opacity=".45"/><stop offset="1" stop-color="#f3b06a" stop-opacity="0"/></linearGradient>
          </defs>
          <path d="M64 28H640" stroke="#293554" stroke-width="1"/>
          <path d="M64 28H640" stroke="url(#ray-t)" stroke-width="2" transform="translate(0,-11)"/>
          <path d="M64 28H640" stroke="url(#ray-b)" stroke-width="2" transform="translate(0,-4)"/>
          <path d="M64 28H640" stroke="url(#ray-v)" stroke-width="2" transform="translate(0,4)"/>
          <path d="M64 28H640" stroke="url(#ray-a)" stroke-width="2" transform="translate(0,11)"/>
        </svg>
        <div id="brand-row">
          <svg width="46" height="40" viewBox="0 0 56 50" aria-hidden="true" id="mark">
          <path d="M2 44L25 4L48 44Z" fill="none" stroke="#5fe3d3" stroke-width="2.5"/>
          <path d="M12 44L30 13L48 44Z" fill="none" stroke="#7fa6ff" stroke-width="2.5"/>
          <path d="M22 44L35 22L48 44Z" fill="none" stroke="#c6a2ff" stroke-width="2.5"/></svg>
          <div><h1>PRISM</h1><p>One take, split into content, speaker, style and room</p></div>
          <span>Local CPU</span>
        </div></header>""")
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
                elem_id="source-audio",
                buttons=[],
                scale=4,
            )
            with gr.Column(min_width=185, elem_id="source-actions"):
                analyse = gr.Button("Analyse", variant="primary", interactive=False)
                replace = gr.UploadButton("Replace WAV", file_types=[".wav"])
                clear = gr.Button("Clear source")
        gr.Markdown(
            "Mic unavailable? Allow microphone access in your browser and check the input "
            "device, or upload a WAV.",
            elem_id="mic-help",
        )
        status = gr.Textbox(
            value=cb.READY,
            show_label=False,
            interactive=False,
            container=False,
            elem_id="status",
        )
        ui.section("02", "Speech factors", "Measured from the source")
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
                speaker = gr.HTML(evidence.factors(None)[0])
            with gr.Column(min_width=230, elem_classes=["panel"]):
                style = gr.HTML(evidence.factors(None)[1])
            with gr.Column(min_width=205, elem_classes=["panel"]):
                background = gr.HTML(evidence.factors(None)[2])
        factors = [speaker, style, background]
        ui.section("03", "Controlled edits", "Change one factor to isolate its effect")
        with gr.Row(equal_height=True):
            controls = [ui.variant(0)]
            gr.HTML('<div class="vs" aria-hidden="true">vs</div>', min_width=1)
            controls.append(ui.variant(1))
        generate = gr.Button("Generate variants", variant="primary", interactive=False)
        feedback = gr.Markdown("", elem_id="feedback")
        ui.section("04", "Comparison", "Both variants start from the same take")
        with gr.Row():
            original, a, b = [
                ui.player(label) for label in ("Source", "Variant A", "Variant B")
            ]
        gr.Markdown(
            "WER compares recognition with a confirmed reference. "
            "Without confirmation, ASR disagreement compares recognition with source ASR."
        )
        scores = gr.HTML(evidence.comparison(cb.Take()), elem_id="comparison")
        with gr.Accordion("Research results and export", open=False):
            scope = gr.Markdown("No source")
            with gr.Row():
                export = gr.Button("Prepare evidence ZIP", interactive=False)
                link = gr.HTML("", elem_id="download")
        take = gr.State(cb.Take())
        token = gr.Textbox(visible=False)
        details = [state, scores, confirm, export, scope, link]
        fast = dict(queue=False, show_progress="hidden")
        # A replacement can submit while an obsolete job drains. Gradio's default
        # "once" silently drops that chained event. Keep execution serialized.
        heavy = dict(
            concurrency_id="cpu",
            concurrency_limit=1,
            trigger_mode="multiple",
            show_progress="hidden",
        )

        def actions(session):
            ready = session.source is not None and not session.pending
            return (
                gr.update(interactive=ready),
                gr.update(
                    interactive=ready and session.analysis is not None and not session.jobs
                ),
            )

        def start(session, run):
            return (
                *cb.start_analysis(session, run),
                gr.update(interactive=False),
                gr.update(interactive=False),
            )

        def submit(session, run, *values):
            return *cb.begin(session, run, *values), gr.update(interactive=False)

        def load(path, session):
            values = cb.load_source(path, session)
            return *values, *cb.factors(session), "", *actions(session)

        # A repeat upload can resolve to the same Gradio cache URL. Accept it
        # directly instead of relying on a programmatic value change.
        source_outputs = [
            original,
            reference,
            status,
            a,
            b,
            raw,
            token,
            *details,
            *factors,
            feedback,
            analyse,
            generate,
        ]
        source.input(load, [source, take], source_outputs, trigger_mode="multiple", **fast)

        def replace_wav(path, session):
            return path, *load(path, session)

        replace.upload(
            replace_wav,
            [replace, take],
            [source, *source_outputs],
            trigger_mode="multiple",
            **fast,
        ).then(
            # Browsers suppress change when the same local file remains selected.
            fn=None,
            js="""() => {
                const picker = document.querySelector('#source-actions input[type=file]');
                if (picker) picker.value = '';
            }""",
            **fast,
        )
        clear.click(
            lambda session: replace_wav(None, session), take, [source, *source_outputs], **fast
        )
        analysis_id = gr.Textbox(visible=False)
        analyse.click(
            start, [take, token], [analysis_id, status, link, analyse, generate], **fast
        ).then(
            cb.analyse_take,
            [analysis_id, take, reference],
            [raw, reference, status],
            **heavy,
        ).then(
            lambda t: (*cb.refresh(t), *cb.factors(t), *actions(t)),
            take,
            [*details, *factors, analyse, generate],
            **fast,
        )
        inputs = [take, token, reference]
        # A single paste can miss Gradio's input event after switching audio modes.
        # change also sees ASR fills. Identical drafts preserve their provenance.
        reference.change(cb.edit, inputs, details, trigger_mode="always_last", **fast)
        confirm.click(cb.confirm_reference, inputs, details, **fast)
        export.click(cb.download, inputs, link, **fast)
        fields_all = []
        for index, ((fields, reset), player, key) in enumerate(
            zip(controls, [a, b], "AB", strict=True)
        ):
            fields_all.extend(fields)

            def changed(session, run, letter=key):
                values = cb.settings_changed(session, run, letter)
                return *values, ("Generating variants…" if session.jobs else "")

            targets = [player, *details, feedback]
            gr.on(
                [field.input for field in fields],
                changed,
                [take, token],
                targets,
                trigger_mode="multiple",
                **fast,
            )

            def restore(session, run, i=index, fn=changed):
                return *cb.reset(i), *fn(session, run)

            reset.click(restore, [take, token], [*fields, *targets], **fast)
        ticket = gr.Textbox(visible=False)
        generate.click(
            submit,
            [take, token, *fields_all],
            [ticket, feedback, a, b, *details, generate],
            **fast,
        ).then(cb.finish, [take, ticket], [a, b, feedback, *details], **heavy).then(
            lambda t: actions(t)[1], take, generate, **fast
        )
    return demo
