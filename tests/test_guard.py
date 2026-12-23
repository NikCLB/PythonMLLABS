from labcore.guard import inspect_file


def test_guard(tmp_path):
    p = tmp_path / "sample"
    p.write_text("token = " + "x" * 20)
    assert "секрет" in inspect_file(p)
    p.write_bytes(bytes(6 * 1024**2))
    assert "размер" in inspect_file(p)
    p.write_text("safe")
    assert inspect_file(p) is None
