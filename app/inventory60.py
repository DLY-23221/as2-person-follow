"""Read-only. Count logical basemaps independently of saved versions."""

import sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
from maps57 import inventory

if __name__ == "__main__":
    root = base.parent / "maps"
    rows = inventory(root)
    print("目录", root)
    for a in rows["files"]:
        print(a["state"], a["path"], "结构特征", a.get("features", "-"))
    print(
        "当前底图",
        rows["total"],
        "程序参与匹配的有效底图（完全相同的副本只算一次）",
        rows["unique"],
        "其他历史或临时快照",
        rows["versions"],
    )
    print("不同底图可能来自同一实验室。指定旧底图时 --map-name 后接上一级文件夹名。")
