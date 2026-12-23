import json

from labcore.alerts import Alerts


def test_alarm(tmp_path):
    path = tmp_path / "alerts"
    a = Alerts(path)
    outputs = [
        a.check("psi", x, 0.23, "review") for x in [0, 0.23, 0.27, 0.45, 0.20, 0.50]
    ]
    assert outputs == [False, False, True, False, False, True]
    assert [json.loads(s)["value"] for s in path.read_text().splitlines()] == [
        0.27,
        0.50,
    ]
