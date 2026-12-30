"""Local PRISM workstation entry point."""

import os


def main():
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    from prism.ui.layout import build
    from prism.ui.theme import CSS, theme

    build().launch(
        theme=theme(),
        css_paths=[CSS],
        share=False,
        run_history=False,
        footer_links=[],
        max_file_size="24mb",
        ssr_mode=False,
    )


if __name__ == "__main__":
    main()
