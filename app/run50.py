"""R6.63 audit tools. No motion outputs."""

from pathlib import Path
import json, sys, time, zipfile, argparse, collections

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base.parent / "core"), str(base.parent)]
import numpy as np
from nav50 import Navigator
from visual53 import Chain
from relink54 import BoxAudit
from resume55 import Audit
from sim50 import SCENES, simulate


def save(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False))


def render(out, groups):
    data = json.dumps(
        groups, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    (out / "routes.html").write_text(
        (base / "viewer.html").read_text().replace("/*ROWS*/", data), encoding="utf8"
    )


def replay(path, out, gap, vmax, *, auto_search=False, search_step=False):
    from layers60 import Trace

    layers = Trace()
    a = Navigator(gap, vmax)
    chain = Chain()
    audit = BoxAudit()
    resumption = Audit()
    results = []
    joint = None
    search57 = reference57 = None
    windows57 = []
    with zipfile.ZipFile(path) as z, (out / "nav50.jsonl").open("x") as log:
        from audit62 import Odometry

        odom = Odometry(z)
        h = json.loads(z.read("summary.json"))
        echoes = None
        if h.get("leg_filter") and h["version"] == "R6.63" and not h.get("echo_cells63"):
            from echoes63 import EchoReview
            echoes = EchoReview()
        if h["version"] not in [
            "R6.48",
            "R6.49",
            "R6.50",
            "R6.51",
            "R6.52",
            "R6.53",
            "R6.54",
            "R6.55",
            "R6.56",
            "R6.57",
            "R6.58",
            "R6.59",
            "R6.60",
            "R6.61",
            "R6.62", "R6.63",
        ] or h.get("brake_test"):
            raise ValueError("需要 R6.48 至 R6.63 普通跟随或预演报告")
        if (
            h["version"]
            in ("R6.55", "R6.56", "R6.57", "R6.58", "R6.59", "R6.60", "R6.61", "R6.62", "R6.63")
        ):
            from follow56 import Follow
            from person6 import settings
            from drive56 import verified
            from follow17 import Map, MID, zero
            from path6 import N

            from recovery57 import plausible
            from person53 import observation

            from tune63 import RECOVER_COS
            config57 = dict(settings()["target"], recover_min_cos=RECOVER_COS)
            joint = Follow(settings(), round(0.36 + gap, 6), max_forward=vmax)
            if h["version"] in (
                "R6.57",
                "R6.58",
                "R6.59",
                "R6.60",
                "R6.61",
                "R6.62", "R6.63",
            ) and (auto_search or h.get("auto_search")):
                from recovery57 import Search

                search57 = Search(settings(), search_step if auto_search else h.get("search_step", False))

            def mask(points):
                m = np.zeros((N, N), bool)
                if points:
                    idx = np.asarray(points, int) + MID
                    if (
                        idx.ndim != 2
                        or idx.shape[1] != 2
                        or idx.min() < 0
                        or idx.max() >= N
                    ):
                        raise ValueError("grid bounds")
                    m[tuple(idx.T)] = True
                return m

        events = (
            list(map(json.loads, z.open("drive_events.jsonl")))
            if "drive_events.jsonl" in z.namelist()
            else []
        )
        last = {e["seq"]: e["cmd"] for e in events if e["event"] == "MOVE"}
        for r in map(json.loads, z.open("trace.jsonl")):
            if echoes and r.get("path", {}).get("strict32") and "map17" in r:
                removed = echoes.apply(r["path"], r["seq"], r["t_s"])
                if removed:
                    m = r["map17"]
                    m["occ"] = [k for k in m["occ"] if tuple(k) not in removed]
            if joint and h["version"] == "R6.56":
                # No raw strip recorded. Evaluate support and trail only. Never fake clearance.
                r.update(back57=True, trail58=True, strips57={})
            r.pop("rear58", None)
            original60 = r.get("nav50", {}).get("planner_mode56")
            before = r["state"]
            if h["version"] not in (
                "R6.53",
                "R6.54",
                "R6.55",
                "R6.56",
                "R6.57",
                "R6.58",
                "R6.59",
                "R6.60",
                "R6.61",
                "R6.62", "R6.63",
            ):
                chain.replay(r)
            hint = (
                audit.step(r)
                if h["version"]
                not in (
                    "R6.55",
                    "R6.56",
                    "R6.57",
                    "R6.58",
                    "R6.59",
                    "R6.60",
                    "R6.61",
                    "R6.62", "R6.63",
                )
                else r.get("relink54")
            )
            if h["version"] == "R6.54":
                resumption.apply(r)
            old = r["follow6"]["why"]
            # R6.63 integrates a complete scan before dropping the late command.
            # Missing scans and historical sensor errors retain pose-only handling.
            timed_out = (old == "PROCESS_STALE" and h["version"] == "R6.63"
                         and r.get("path", {}).get("status") == "OK" and "map17" in r
                         and not r.get("timing21", {}).get("ended", False))
            if joint is None:
                o = a.step(r)
            elif old == "PROCESS_STALE" and not timed_out:
                joint.stale60()
                o = joint.nav.step(r)
            else:
                g = None
                if "map17" in r:
                    d = r["path"]
                    m = r["map17"]
                    g = Map(
                        mask(m["floor50"]),
                        mask(d["evidence19"]["confirmed"]),
                        d["twist"],
                        d,
                        mask(m["weak"]),
                        mask(m["drops"]),
                    )
                plan = joint.step(r, g, search=search57)
                if timed_out:
                    r["nav50"]["kept_route63"] = joint.expire63(plan, pure=True)
                if search57:
                    search57.remember(r, plan)
                    r["nav50"]["seek57"] = r.get("seek57")
                r["nav50"]["usage57"] = r.get("usage57")
                if plan["valid"] and not verified(
                    dict(plan, t=r["t_s"]), auto_search=search57 is not None, max_forward=vmax
                ):
                    # Match preview50's recorded stop when search was disabled.
                    # Unexpected rejects still abort the replay.
                    if (old != "PLAN_INVALID" or search57 is not None
                            or plan["why"] != "IDENTITY_SCAN"):
                        raise ValueError("motion verifier rejected frame " + str(r["seq"]))
                    joint.reset()
                    zero(plan, "PLAN_INVALID")
                o = r["nav50"]
                o["planner_mode56"] = o["mode"]
                o["proposed56"] = o["cmd"]
                if plan.get("action57") == "BACKUP":
                    o["odom62"] = odom.check(r, plan)
                o["cmd"] = plan["cmd"]
                o["control56"] = plan["why"]
                if r["sweep17"].get("speed_limited63"):
                    o["speed_limited63"] = r["sweep17"]["speed_limited63"]
                if plan["why"] == "UNKNOWN_GROUND":
                    o["ground_tests63"] = r["sweep17"]["tests"]
                o["pass56_m"] = plan.get("corridor38", {}).get(
                    "width_m", plan.get("proof57", {}).get("width")
                )
                if plan.get("action57"):
                    o["mode"] = plan["why"]
                if not plan["valid"] or not any(plan["cmd"]):
                    o["mode"] = plan["why"]
                    joint.nav.local.prev[:] = 0
            # Identity evidence only. No point masks or new measurements exist in legacy reports.
            if joint and h["version"] in (
                "R6.56",
                "R6.57",
                "R6.58",
                "R6.59",
                "R6.60",
                "R6.61",
                "R6.62", "R6.63",
            ):
                if observation(r, True) == "OK":
                    reference57 = (
                        r["task"],
                        r["target_id"],
                        r["seq"],
                        r["t_s"],
                        r["box"],
                    )
                elif (
                    reference57
                    and r["state"] in ("LOST", "CONFIRM")
                    and 0 < r["t_s"] - reference57[3] <= 4
                    and reference57[:2] == (r["task"], r["identity"].get("prior_id"))
                ):
                    member = plausible(r, reference57[4], config57)
                    if member and member["id"] != reference57[1]:
                        z = windows57[-1] if windows57 else {}
                        if (
                            z.get("end") == r["seq"] - 1
                            and z["reference"] == reference57[2]
                            and z["candidate"] == member["id"]
                        ):
                            z["end"] = r["seq"]
                        else:
                            windows57.append(
                                dict(
                                    reference=reference57[2],
                                    previous=reference57[1],
                                    candidate=member["id"],
                                    start=r["seq"],
                                    end=r["seq"],
                                )
                            )
                        o["appearance_only57"] = member["id"]
            if r.get("rear58"):
                o["rear58"] = r["rear58"]
            if r.get("path", {}).get("near18_truncated"):
                o["near18_truncated"] = True
            if echoes and o.get("mode") == "PATH_BLOCKED" and o.get("near18_truncated"):
                o["echo_review63"] = "INCOMPLETE_LOG"
            if r.get("resume55"):
                o["resume55"] = r["resume55"]
            if hint:
                o["relink54"] = hint
            o.update(
                state_before=before,
                state53=r["state"],
                selected53=r.get("target_id"),
                visual53=r.get("visual53"),
            )
            o.update(seq=r["seq"], t=r["t_s"], old=old, sent=last.get(r["seq"]))
            layers.attach(o, r)
            o["actual60"] = original60
            log.write(json.dumps(o, allow_nan=False) + "\n")
            results.append(o)
        odom.close()
    ms = [o["ms"] for o in results if "ms" in o]
    totals = dict(
        source=path.name,
        recorded_auto_search=bool(h.get("auto_search")),
        auto_search=search57 is not None,
        search_step=bool(search57 and search57.step),
        path_blocked_incomplete63=sum(o.get("echo_review63") == "INCOMPLETE_LOG" for o in results),
        max_forward_mps=vmax,
        peak_planned_mps=max((o["cmd"][0] for o in results), default=0.0),
        appearance_candidates_only57=windows57,
        rear58=collections.Counter(
            (o.get("rear58") or {}).get("reason", "NO_SAMPLE") for o in results
        ),
        rear_map_queries63=sum(bool(o.get("rear58", {}).get("coverage_query63")) for o in results),
        rear_locked_frames63=sum(bool(o.get("rear58", {}).get("locked63")) for o in results),
        map_support58=sum(
            1 for o in results if o.get("rear58", {}).get("source") == "ONLINE_MAP"
        ),
        prepared_reverse_cm=collections.Counter(
            round(100 * o["rear58"]["limit_m"]) for o in results
            if o.get("planner_mode56") == "PREPARE_BACKUP"
            and o.get("rear58", {}).get("source") == "ONLINE_MAP"
        ),
        reverse_odom_original_time62=collections.Counter(
            o.get("odom62", "NO_PLAN") for o in results if o["cmd"][0] < 0
        ),
        original_stop_reasons62=collections.Counter(
            x.get("why") for x in events if x["event"] == "STOP"
        ),
        reverse_plans58=sum(o["cmd"][0] < 0 for o in results),
        frames=len(results),
        audit55=collections.Counter(
            o["resume55"].get("audit", "PREVIEW") for o in results if o.get("resume55")
        ),
        description55="R6.54 uses CAD_Z90 XY as a proxy only where matching evidence was recorded."
        if h["version"] == "R6.54"
        else "",
        relink54=collections.Counter(
            o["relink54"]["result"] for o in results if o.get("relink54")
        ),
        visual_before=collections.Counter(o["state_before"] for o in results),
        visual_after=collections.Counter(o["state53"] for o in results),
        control_replay56=joint is not None,
        minimum_checked_m=min(
            (o["pass56_m"] for o in results if o.get("pass56_m")), default=None
        ),
        note56="Reconstructed from recorded grid and targets. No raw sensor, timing or actuator replay.",
        states=collections.Counter(o["mode"] for o in results),
        ms50_95_99=np.percentile(ms, [50, 95, 99]).round(2).tolist() if ms else [],
        actuator_calls=0,
    )
    if h["version"] == "R6.48" and len(results) == 1096 and max(last, default=0) == 731:
        rows = [o for o in results if 693 <= o["seq"] <= 731]
        totals["case693_731"] = dict(
            states=collections.Counter(o["mode"] for o in rows),
            left=sum(float(o["cmd"][2]) > 0 for o in rows),
            moving=sum(float(o["cmd"][0]) > 0 for o in rows),
            old_left=sum(bool(o["sent"] and o["sent"][2] > 0) for o in rows),
        )
    save(out / "summary.json", totals)
    print(json.dumps(totals, indent=2), flush=True)
    render(out, {"回放 · " + h["version"]: results})


def tests(out):
    groups = {}
    checks = []
    for key in SCENES:
        report, log = simulate(key)
        print(report, flush=True)
        checks.append(report)
        groups[key] = log
    save(out / "simulation.json", checks)
    render(out, groups)
    for r in checks:
        name = r["name"]
        if name in ("closed", "no_rear"):
            if any(any(f["cmd"]) for f in groups[name]):
                raise RuntimeError("unexpected movement " + name)
        elif r["result"] != "AT_DISTANCE":
            raise RuntimeError("did not arrive " + name)
        if name == "back" and not r["actions"].get("BACKUP"):
            raise RuntimeError("no retreat")
        if name == "slit" and not any(
            0.95 <= o["pose"][0] <= 1.4 and o["pose"][1] < -0.9 for o in groups[name]
        ):
            raise RuntimeError("narrow gap")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--simulate", action="store_true")
    ap.add_argument("--front-gap", type=float, default=0.5)
    ap.add_argument("--auto-search", action="store_true",
                    help="回放时启用搜索，搭配 --search-step 允许移动。默认沿用报告设置")
    ap.add_argument("--search-step", action="store_true",
                    help="回放时允许搜索阶段移动，需要 --auto-search")
    from tune63 import FORWARD_PROFILES
    ap.add_argument("--max-forward", type=float, choices=FORWARD_PROFILES, default=0.30)
    ap.add_argument(
        "--out",
        type=Path,
        default=base.parent / "runs" / ("AS2_R663_" + str(time.time_ns())),
    )
    args = ap.parse_args()
    if args.search_step and not args.auto_search:
        ap.error("--search-step 需要 --auto-search")
    if args.simulate and args.auto_search:
        ap.error("--auto-search 仅供报告回放")
    if args.simulate and (args.front_gap != 0.5 or args.max_forward != 0.30):
        ap.error("仿真回归使用固定参数，间距和速度选项只用于报告回放")
    if not 0.50 <= args.front_gap <= 1.13:
        ap.error("front gap outside supported range")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.replay:
        replay(args.replay, args.out, args.front_gap, args.max_forward,
               auto_search=args.auto_search, search_step=args.search_step)
    else:
        tests(args.out)
    print("本机回放", args.out / "routes.html")
