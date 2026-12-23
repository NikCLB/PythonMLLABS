"""Export self-contained lab materials from the verified project ZIP."""

import hashlib
import json
import posixpath
import re
import sys
import zipfile
from pathlib import Path
from shutil import copyfile

REQUIRED = {
    1: "lab1_report.md eda_stats.csv precommit_config.yaml precommit_block.log hash_manifest.json balance.png",
    2: "lab2_report.md ml_metrics.csv ml_model.joblib config_negative_test.log",
    3: "lab3_report.md dl_report.md dl_metrics.csv dl_model.pt memory_compare.csv",
    4: "lab4_report.md validator_metrics.csv validator_params.npz validator_negative.log",
    5: "lab5_report.md synthetic_metrics.csv generator_config.json generator_tests.log",
    6: "lab6_report.md service_tests.log registry.json",
    7: "lab7_report.md parallel_benchmark.csv drift_metrics.csv evidently.json",
    8: "lab8_report.md alerts_sample.jsonl install.log artifacts_manifest.json defense_checklist.md",
}
URL = "https://github.com/NikCLB/PythonMLLABS/blob/main/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(path, n):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        for key in REQUIRED[n].split():
            assert z.getinfo(f"reports/LAB{n}/" + key).file_size > 0
        for key in [
            f"videos/lab{n}.mp4",
            "review.md",
            "critical_comment.md",
            "reports/LAB8/defense_checklist.md",
        ]:
            assert z.getinfo(key).file_size > 0
        if n == 8:
            for key in ["load_x20", "incidents_x10", "retest_x30"]:
                assert z.getinfo("videos/" + key + ".mp4").file_size > 0
            manifest = "reports/LAB8/artifacts_manifest.json"
        else:
            manifest = "package_manifest.json"
        entries = json.loads(z.read(manifest))
        assert {k for k in names if not k.endswith("/")} == {
            e["path"] for e in entries
        } | {manifest}
        for entry in entries:
            data = z.read(entry["path"])
            assert len(data) == entry["bytes"] and digest(data) == entry["sha256"]
            if entry["path"].endswith(".md"):
                for link in re.findall(r"\]\(([^)]+)\)", data.decode()):
                    if link.startswith(("http", "#")):
                        continue
                    dest = posixpath.normpath(
                        posixpath.join(posixpath.dirname(entry["path"]), link)
                    )
                    assert dest in names or any(
                        k.startswith(dest + "/") for k in names
                    ), (entry, link)
        print(path.name, len(entries), "hashes OK", path.stat().st_size)


def build(archive):
    out = archive.parent
    with zipfile.ZipFile(archive) as z:
        files = {k: z.read(k) for k in z.namelist() if not k.endswith("/")}
    for n in range(1, 8):
        dest = out / f"LAB{n}.zip"
        keep = {
            k
            for k in files
            if k.startswith(("labcore/", "configs/", "data/", f"reports/LAB{n}/"))
        }
        keep.update(
            [
                "reports/LAB1/hash_manifest.json",
                "reports/LAB8/defense_checklist.md",
                "reports/tracking.csv",
                "variant.md",
                "review.md",
                "critical_comment.md",
                "pyproject.toml",
                "requirements.lock",
                f"videos/lab{n}.mp4",
                "reports/LAB8/incidents_log.json",
                "reports/LAB8/synthetic_split.json",
            ]
        )
        if n == 1:
            keep.update(
                [
                    ".gitignore",
                    ".gitattributes",
                    ".pre-commit-config.yaml",
                    ".github/workflows/check.yml",
                    ".github/pull_request_template.md",
                    "ruff.toml",
                    "tests/test_guard.py",
                ]
            )
        if n in (3, 4, 6, 7):
            keep.update(
                [
                    "reports/LAB2/ml_metrics.csv",
                    "reports/LAB2/ml_model.joblib",
                    "reports/LAB2/verification.json",
                ]
            )
        if n in (6, 7):
            keep.update(
                [
                    "reports/LAB3/dl_metrics.csv",
                    "reports/LAB3/dl_model.pt",
                    "reports/LAB4/validator_params.npz",
                    "reports/LAB6/registry.json",
                ]
            )
        if n == 5:
            keep.add("tests/test_generator.py")
        keep.add("README.md")
        items = {}
        for key in sorted(keep):
            if key == "README.md":
                items[key] = f"""# Лабораторная работа {n} · вариант 03

[Отчёт](reports/LAB{n}/lab{n}_report.md) · [Скринкаст](videos/lab{n}.mp4) · [Обязательные файлы](reports/LAB{n}/)

[Рецензия БЯМ, пункт {n}](review.md) · [Критический комментарий](critical_comment.md) · [Чек-лист и ИИ](reports/LAB8/defense_checklist.md)

Оценки БЯМ относятся ко всему циклу из восьми работ. Ссылки за пределами комплекта открывают [полный репозиторий](https://github.com/NikCLB/PythonMLLABS). Для проверки распакуйте ZIP и выполните из корневой папки с Python 3.12 команду `python -m labcore.check {n} verify`. Список файлов и контрольных сумм находится в [манифесте архива](package_manifest.json). [Настройка окружения и полное воспроизведение]({URL}README.md).
""".encode()
                continue
            data = files[key]
            if key.endswith(".md"):

                def target(m, key=key, keep=keep):
                    link = m[1]
                    resolved = posixpath.normpath(
                        posixpath.join(posixpath.dirname(key), link)
                    )
                    if link.startswith(("http", "#")) or resolved in keep:
                        return m[0]
                    return "](" + URL + resolved + ")"

                data = re.sub(r"\]\(([^)]+)\)", target, data.decode()).encode()
            items[key] = data
        manifest = [
            {"path": k, "bytes": len(d), "sha256": digest(d)} for k, d in items.items()
        ]
        items["package_manifest.json"] = json.dumps(manifest, indent=2).encode()
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as package:
            for k, d in items.items():
                package.writestr(k, d)
        validate(dest, n)
    copyfile(archive, out / "LAB8.zip")
    validate(out / "LAB8.zip", 8)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
