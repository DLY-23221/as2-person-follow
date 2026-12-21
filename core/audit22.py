"""Compare original and new forward probes on stationary reports. No motion client."""

import copy, json, zipfile
from collections import Counter
from replay19 import grid
from follow17 import Map, RecordedBank, refine, LIMIT, PROBE
from sweep16 import plan
from path6 import MID
from evidence19 import Confirmation, blocking_causes


def forward(m):
    for travel in (0.0, PROBE):
        verdict = plan(m.occupied, m.floor, (0.12, 0.0, 0.0), LIMIT, travel)
        if verdict["status"] != "CLEAR":
            break
    return verdict


def review(path):
    with zipfile.ZipFile(path) as z:
        if (
            z.getinfo("summary.json").file_size > 2**20
            or z.getinfo("trace.jsonl").file_size > 256 * 2**20
        ):
            raise ValueError("报告过大")
        meta = json.loads(z.read("summary.json"))
        if not meta.get("preview") or meta.get("version") not in ("R6.21", "Box21"):
            raise ValueError("需要 R6.21 或 Box21 只读报告")
        rows = list(map(json.loads, z.read("trace.jsonl").splitlines()))
    bank = RecordedBank()
    confirm = Confirmation()
    phases = {}
    changes = []
    diff = 0
    counts = Counter()
    sources = Counter()
    for r in rows:
        phase = r.get("phase", "UNMARKED")
        s = phases.setdefault(phase, Counter())
        if "map17" not in r:
            confirm.reset()
            s["no_map"] += 1
            continue
        s["usable"] += 1
        d = copy.deepcopy(r["path"])
        before = d.pop("evidence19")
        m = Map(grid(r, "floor"), grid(r, "occ"), d["twist"], d, grid(r, "weak"), grid(r, "drops"))
        orig = forward(m)["status"]
        if "probe" in r:
            diff += int(orig != r["probe"]["status"])
        for i, j, k in before["changed"]:
            m.occupied[MID + i, MID + j] = True
        refine(m, r["t_s"], confirm, bank, r["seq"])
        decision = forward(m)
        now = decision["status"]
        audit = m.diag["evidence19"]
        counts[audit["status"]] += 1
        s["old_blocked"] += int(orig == "TRAJECTORY_BLOCKED")
        s["new_blocked"] += int(now == "TRAJECTORY_BLOCKED")
        s["other_new"] += int(now not in ("TRAJECTORY_BLOCKED", "CLEAR"))
        if now == "TRAJECTORY_BLOCKED":
            sources[blocking_causes(audit, decision["hits"], r["map17"]["drops"])] += 1
        for group in audit["clusters"]:
            assert group["decision"] != "CONFIRMED" or group["count"] >= 10
        if r.get("follow6", {}).get("why") == "PROCESS_STALE":
            confirm.reset()
        if orig != now:
            changes.append(
                dict(
                    seq=r["seq"],
                    phase=phase,
                    old=orig,
                    new=now,
                    decisions=[[a["decision"], a["count"], a["protect"]] for a in audit["clusters"]],
                )
            )
    return dict(
        rows=len(rows),
        phases=phases,
        recorded_probe_mismatch=diff,
        map_status=counts,
        new_causes=sources,
        changed_frames=len(changes),
        examples=changes[:12],
    )
