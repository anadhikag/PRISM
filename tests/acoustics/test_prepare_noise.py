from prism.acoustics.prepare_noise import SHARES, assign


def test_each_source_has_one_split():
    splits = assign([str(i // 2) for i in range(80)])
    assert len(splits) == 40 and set(splits.values()) == set(SHARES)
    assert splits == assign([str(i) for i in range(40)])
