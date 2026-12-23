import re
import sys
from pathlib import Path

PATTERN = re.compile(
    rb"(?i)(?:gh[pousr]_[\w]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|(?:api_key|password|secret|token)\s*[:=]\s*['\"]?[\w+/.-]{12,})"
)


def inspect_file(path):
    if path.stat().st_size > (48 if path.suffix in {".webm", ".mp4"} else 5) * 1024**2:
        return "Превышен размер файла"
    data = path.read_bytes()
    if b"\x00" not in data and PATTERN.search(data):
        return "Обнаружен возможный секрет"


if __name__ == "__main__":
    for name in sys.argv[1:]:
        error = inspect_file(Path(name))
        if error:
            sys.exit(f"{name}: {error}")
