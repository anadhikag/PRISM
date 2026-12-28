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
        <div><h1>PRISM</h1><p>Controlled speech editing</p></div><span>Local CPU</span></header>""")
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
            with gr.Column(min_width=185, elem_id="source-actions"):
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
        with gr.Row():
            controls = [ui.variant(0), ui.variant(1)]
        generate = gr.Button("Generate variants", variant="primary")
        feedback = gr.Markdown("", elem_id="feedback")
        ui.section("04", "Comparison", "Both variants start from the same take")
        with gr.Row():
            original, a, b = [
                ui.player(label) for label in ("Source", "Variant A", "Variant B")
            ]
        gr.Markdown(
            "WER measures word edits between the confirmed reference and recognized speech."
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

        def enable():
            return gr.update(interactive=True)

        def start(session, run):
            return *cb.start_analysis(session, run), gr.update(interactive=False)

        def submit(session, run, *values):
            return *cb.begin(session, run, *values), gr.update(interactive=False)

        def load(path, session):
            values = cb.load_source(path, session)
            return *values, *cb.factors(session), "", enable(), enable()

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
        analyse.click(start, [take, token], [analysis_id, status, link, analyse], **fast).then(
            cb.analyse_take,
            [analysis_id, take, reference],
            [raw, reference, status],
            **heavy,
        ).then(
            lambda t: (*cb.refresh(t), *cb.factors(t), gr.update(interactive=not t.pending)),
            take,
            [*details, *factors, analyse],
            **fast,
        )
        inputs = [take, token, reference]
        reference.input(cb.edit, inputs, details, trigger_mode="always_last", **fast)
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
            lambda t: gr.update(interactive=not t.jobs), take, generate, **fast
        )
    return demo
