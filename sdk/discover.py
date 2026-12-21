"""Find SDK files, without importing or executing anything found on disk."""

import hashlib
import os
import stat
import time
import zipfile
from pathlib import Path

LOCAL = Path(__file__).resolve().parent
REFERENCE = LOCAL / "vendor" / "unitree_sdk2py.zip"
PIN = "8c167af3c745ed9c345d38b5b57515ab6a78b4b80aaaa93d5d6b3a5679288de6"
SKIP = {
    ".git",
    ".cache",
    ".npm",
    ".vscode",
    ".config",
    ".mozilla",
    ".ssh",
    ".gnupg",
    ".thunderbird",
    ".cargo",
    "__pycache__",
    "node_modules",
    "Trash",
    "pkgs",
    ".ros",
    "runs",
    "snap",
    ".rustup",
    "wandb",
    "datasets",
    "checkpoints",
    "weights",
}


def inventory(roots, seconds=8):
    """List paths only. Don't follow symlinks or expand arbitrary archives."""
    result = {k: [] for k in ("SDK_PY", "SDK_CPP", "SDK_ZIP", "AS2_DOC", "ROS2", "ARCHIVE")}

    def add(key, p):
        if p not in result[key]:
            result[key].append(p)

    limit = time.monotonic() + seconds
    queue = [Path(p).expanduser().resolve() for p in roots]
    seen = set()
    while queue:
        p = queue.pop()
        if p in seen or p == LOCAL or (p.name == "vendor" and p.parent.name in {"r3_rgb", "as2_rgb"}):
            continue
        if time.monotonic() > limit:
            print("SCAN_PARTIAL  搜索超时，可用 --search-root 指定 SDK 所在目录。")
            break
        seen.add(p)
        if p.name == "unitree_sdk2py":
            add("SDK_PY", p)
            continue
        if p.name == "unitree" and (
            (p / "robot/go2/video/video_client.hpp").is_file()
            or (p / "robot/as2/sport/sport_client.hpp").is_file()
        ):
            add("SDK_CPP", p)
            continue
        if (
            p.name.lower().startswith("unitree_sdk2")
            and not p.name.lower().startswith(("unitree_sdk2py", "unitree_sdk2_python"))
            and (p / "include/unitree").is_dir()
        ):
            add("SDK_CPP", p / "include/unitree")
        if p.name.lower().startswith("unitree_ros2"):
            add("ROS2", p)
        try:
            with os.scandir(p) as entries:
                for entry in entries:
                    if entry.name in SKIP:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        queue.append(p / entry.name)
                    elif entry.is_file(follow_symlinks=False):
                        n = entry.name.lower()
                        if (
                            "as2" in n
                            and ("sdk" in n or "开发" in n or "guide" in n)
                            and n.endswith((".pdf", ".html"))
                        ) or n in ("about_as2.md", "multimedia_services.md"):
                            add("AS2_DOC", p / entry.name)
                        if n.startswith(
                            (
                                "unitree_sdk2_python",
                                "unitree_sdk2py",
                                "unitree-sdk2-python",
                            )
                        ) and n.endswith((".zip", ".whl")):
                            add("SDK_ZIP", p / entry.name)
                        elif (
                            "unitree_sdk" in n
                            or "docs_protocols" in n
                            or "unitree_ros2" in n
                            or ("as2" in n and "sdk" in n)
                        ) and n.endswith((".zip", ".tar.gz", ".tgz", ".part01")):
                            add("ARCHIVE", p / entry.name)
        except OSError:
            continue
    return result


def reference():
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != PIN:
        raise ValueError("内置 SDK 校验失败")
    with zipfile.ZipFile(REFERENCE) as z:
        return {n: z.read(n) for n in z.namelist() if n.endswith(".py") and n.startswith("unitree_sdk2py/")}


def read_matching(src, ref):
    """Read only fixed filenames and sizes. Reject modified bytes and extra code."""
    src = Path(src)
    if src.is_dir():
        root = src if src.name == "unitree_sdk2py" else src / "unitree_sdk2py"
        data = {}
        for name, expected in ref.items():
            f = root / name.split("/", 1)[1]
            st = f.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_size != len(expected):
                raise ValueError("源文件类型或大小不匹配")
            with f.open("rb") as h:
                b = h.read(len(expected) + 1)
            if b != expected:
                raise ValueError("SDK 版本不同")
            data[name] = b
        return data
    if not src.is_file() or src.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("非标准 SDK ZIP")
    with zipfile.ZipFile(src) as z:
        needle = "unitree_sdk2py/go2/video/video_client.py"
        bases = [n[: -len(needle)] for n in z.namelist() if n.endswith(needle)]
        if len(bases) != 1:
            raise ValueError("没有唯一的 SDK2 Python 目录")
        data = {}
        for name, expected in ref.items():
            item = z.getinfo(bases[0] + name)
            if item.file_size != len(expected):
                raise ValueError("SDK 文件大小不匹配")
            with z.open(item) as h:
                b = h.read(len(expected) + 1)
            if b != expected:
                raise ValueError("SDK 版本不同")
            data[name] = b
        return data


def resolve_sdk(root=None, specific=None):
    result = inventory([root or Path.home()])
    for kind, files in result.items():
        for f in sorted(files)[:10]:
            extra = ""
            if kind == "SDK_PY":
                extra = "  as2.sport=" + str((f / "as2/sport/sport_client.py").is_file())
            print(kind, f, extra, flush=True)
    ref = reference()
    candidates = (
        [Path(specific).expanduser().absolute()]
        if specific
        else sorted(result["SDK_PY"]) + sorted(result["SDK_ZIP"])
    )
    for p in candidates:
        try:
            read_matching(p, ref)
        except (
            KeyError,
            ValueError,
            RuntimeError,
            OSError,
            zipfile.BadZipFile,
            EOFError,
            NotImplementedError,
        ) as e:
            print(
                "SDK_SKIP", p, str(e)[:125] if isinstance(e, ValueError) else type(e).__name__, flush=True
            )
            if specific:
                raise ValueError("指定的 SDK 与核对版本不一致或不完整，未执行其中的代码。") from e
            continue
        print(f"SDK_SOURCE  local  {p}  ({len(ref)} verified files)", flush=True)
        return p
    print(
        "SDK_SOURCE  bundled  本次查询未找到匹配的 SDK2 Python，使用随包隔离副本。",
        flush=True,
    )
    return None


def stage(directory, src):
    ref = reference()
    data = read_matching(src, ref) if src else ref
    for name, b in data.items():
        path = Path(directory) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(b)
