import pytest

from radiolab.dsp.metar import MetarCollector, parse_metar


@pytest.mark.parametrize(
    "body, expected",
    [
        ("27008KT 9999 FEW030 12/07 Q1013", "9999"),
        ("27008KT FEW030 12/07 Q1013", None),
        ("VRB03KT CAVOK", "CAVOK"),
        ("27008KT 10SM", "10SM"),
        ("27008KT 1 1/2SM", "1 1/2SM"),
        ("27008KT 1/2SM", "1/2SM"),
        ("27008KT P6SM", "P6SM"),
        ("VRB03KT 0800 R27/0400D FG", "0800"),
    ],
)
def test_visibility_uses_a_complete_metar_field(body, expected):
    parsed = parse_metar(f"METAR LFPG 251200Z {body}")

    assert parsed is not None
    assert parsed["visibility"] == expected


def test_collector_does_not_readd_an_older_duplicate():
    collector = MetarCollector()
    first = "METAR LFPG 251200Z 27008KT 9999 FEW030 12/07 Q1013"
    messages = [first] + [
        f"METAR EGKK 2512{i:02d}Z 27008KT 9999 FEW030 12/07 Q1013"
        for i in range(6)
    ]

    for message in messages:
        assert len(collector.feed(message + "\n")) == 1

    assert collector.feed(first + "\n") == []
    assert len(collector.messages) == len(messages)

    collector.clear()
    assert len(collector.feed(first + "\n")) == 1
