from pathlib import Path

from labcore.check import check


def test_reports():
    for i in range(1, 8):
        check(i, "report")
        check(i, "files")
    check(1, "hash")
    for i in [2, 3, 4]:
        for key in ["model", "compare", "negative"]:
            check(i, key)
    for key in ["similar", "random", "seed", "tests"]:
        check(5, key)
    for key in ["contracts", "registry", "load", "switch"]:
        check(6, key)
    for key in ["clean", "shift", "prior"]:
        check(7, key)
    if Path("reports/LAB8/artifacts_manifest.json").exists():
        check(8, "manifest")
        check(8, "load")
