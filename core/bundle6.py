"""Include only numeric reports and explicitly selected photos from the diagnostic run."""

from __future__ import annotations

import shutil
import re

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


from wire43 import save


def bundle(folder, summary, image_files=()):
    public = folder / "report"
    public.mkdir(exist_ok=True)
    save(public / "summary.json", summary)
    dest = folder / (folder.name + "_report.zip")
    # Never add the raw/ or local/ directory here.
    with ZipFile(dest, "x", ZIP_DEFLATED, compresslevel=5) as z:
        for f in sorted(public.iterdir()):
            if f.is_file() and not f.is_symlink() and f.suffix in (".json", ".jsonl"):
                z.write(f, f.name)
        if image_files:
            base = public / "images"
            if (
                not (summary.get("near_check") or summary.get("preview"))
                or summary.get("mode") != "observe"
                or base.is_symlink()
                or not summary.get("images", {}).get("enabled")
            ):
                raise ValueError("需要只读图片诊断")
            for image in image_files:
                if (
                    image.parent != base
                    or image.is_symlink()
                    or not image.is_file()
                    or not re.fullmatch(r"[0-9]{6,12}_(?:rgb[.]jpg|review[.]jpg|points[.]npz)", image.name)
                ):
                    raise ValueError("非预期的报告图片或点云文件")
                z.write(image, "images/" + image.name, compress_type=0)
    print("原报告", dest, flush=True)
    out = Path.home() / "下载"
    out.mkdir(parents=True, exist_ok=True)
    for n in range(1000):
        target = out / (dest.name if n == 0 else f"{dest.stem}_{n}.zip")
        try:
            fp = target.open("xb")
        except FileExistsError:
            continue
        try:
            with fp, dest.open("rb") as src:
                shutil.copyfileobj(src, fp)
            if target.stat().st_size != dest.stat().st_size:
                raise OSError("ZIP 长度校验失败")
            with ZipFile(target) as z:
                if z.testzip() is not None:
                    raise OSError("ZIP CRC 校验失败")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        print("已复制到", target, flush=True)
        return target
    raise OSError("报告重名过多")
