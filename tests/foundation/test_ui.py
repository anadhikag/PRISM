from prism.ui import callbacks as cb
from prism.ui.layout import build
from prism.ui.theme import CSS, theme


def test_reset(tmp_path):
    assert cb.reset(0) == ("bedroom", "none", 15.0, 0.0)
    assert cb.reset(1) == ("cathedral", "none", 15.0, 0.0)
    assert cb.select_source(None) == (None, "", cb.READY, None, None)
    clip = tmp_path / "x.wav"
    clip.write_bytes(b"unchanged")
    assert cb.select_source(clip)[0] == clip.read_bytes()
    assert "unavailable" in cb.unavailable("x.wav")


def test_layout():
    assert theme() and CSS.is_file()
    demo = build()
    assert sum(block.get_block_name() == "audio" for block in demo.blocks.values()) == 4
