from pathlib import Path

from labcore.check import check


def test_reports():
    for i in range(1, 9):
        check(i, "report")
        check(i, "files")
        check(i, "verify")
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
        check(8, "compare")
        check(8, "setup")
        check(7, "windows")
        check(6, "monitor")
        check(6, "incident")
        check(7, "incident")
