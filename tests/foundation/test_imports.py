import subprocess
import sys


def test_clean_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import app, pipeline, prism.ui.layout
assert not any(name.split('.')[0] in {'tests','torch','speechbrain','transformers','faster_whisper','pyworld'} for name in sys.modules)
""",
        ],
        check=True,
        timeout=90,
    )
