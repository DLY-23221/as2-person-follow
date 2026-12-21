"""Check local model hashes. Fetch a missing model only from its pinned upstream."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "weights"
OMZ = "person-reidentification-retail-0288"
url = f"https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/{OMZ}/FP16/"
FILES = {
    "yolo11s-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt",
        "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3",
    ),
    OMZ + ".xml": (url + OMZ + ".xml", "0d5021c772e603dce69d9ef2e326ecf0a43234cc8b4c5bb5e8aa566f090bdb51"),
    OMZ + ".bin": (url + OMZ + ".bin", "08e24c2f1dd976ff8e1f667b93db2950ac8db8da09e163e1ca6463b82d1dbc42"),
}


def verify(p, sha):
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"模型摘要不匹配，请检查 {p}。不自动覆盖同名文件。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    BASE.mkdir(exist_ok=True)
    for name, (src, sha) in FILES.items():
        path = BASE / name
        if not path.exists() and not args.check_only:
            with tempfile.TemporaryDirectory(dir=BASE) as work:
                temp = Path(work) / name
                with urllib.request.urlopen(src, timeout=60) as inp, temp.open("wb") as out:
                    shutil.copyfileobj(inp, out)
                verify(temp, sha)
                temp.replace(path)
        verify(path, sha)
        print("OK", name)


if __name__ == "__main__":
    main()
