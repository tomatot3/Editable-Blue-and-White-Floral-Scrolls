"""Build flower supports on the original vine using StructVine attachment rules."""
from functools import lru_cache
import numpy as np
import flower_mounting_v1 as fm
import run_formal_cases as formal


@lru_cache(None)
def spec(pid):
    if not formal._WORKER:
        formal._init_worker()
    db = formal._WORKER
    return db["strategies"][pid], db["stage3_plan_contract"], db["inputs"][pid]["morphology"]


def mechanism(pid):
    return spec(pid)[0]["flower_mount"]["mechanism"]


def context(z, pid, flower):
    a = {**z["analysis"], "prototype_id": pid}
    a["flowers"] = [flower if f["flower_id"] == flower["flower_id"] else f for f in a["flowers"]]
    return a


def other(z, f):
    return [m for m in z["flower_mount_plan"]["mounts"] if m["flower_id"] != f["flower_id"]]


def supported(a, f, orig, candidate, rest):
    if not 0 <= candidate["root"][0] <= 1:
        return False
    if fm._mount_conflicts(candidate, a, rest):
        return False
    if candidate["geometry"]["minimum_precontact_ellipse_value"] < 1 - 2e-6:
        return False
    return True


def valley(z, pid, f, orig):
    a = context(z, pid, f)
    rest = other(z, f)
    row = next(r for r in fm._sw1_root_rows(a) if r[0]["flower_id"] == f["flower_id"])
    _, candidates, reach, trough = row
    if abs(orig["route"]["detected_trough_s"] - trough) > 1e-8:
        return
    for rank, (_, sample, _) in enumerate(candidates, 1):
        t = sample["s"]
        if abs(t - orig["root_s"]) < 1e-7:
            continue
        if any(
            fm._circular_distance(t, n["root_s"]) < fm.SW1_SHARED_ROOT_MINIMUM_S_GAP for n in rest
        ):
            continue
        if any((orig["root_s"] - n["root_s"]) * (t - n["root_s"]) <= 0 for n in rest):
            continue
        cand = fm._build_sw1_mount_candidate(a, f, sample, reach, trough, rank)
        if not np.allclose(cand["contact_point"], orig["contact_point"], rtol=0, atol=1e-8):
            continue
        if supported(a, f, orig, cand, rest):
            yield cand


def sw3_policy(pid):
    return spec(pid)[1]["initial_layout_constraints"]["sw3_remote_terminal_support"]


def tangent(z, pid, f, orig, move):
    # Restrict only the candidate arc distance, staying inside the original permitted
    # interval. The actual root, tangent, waypoint and both cubics use Chapter 1.
    a = context(z, pid, f)
    rest = other(z, f)
    pol = sw3_policy(pid)
    near = f["nearest_backbone_s"]
    lo, hi = (
        pol["minimum_arc_distance_from_nearest_flower_mount"],
        pol["maximum_arc_distance_from_nearest_flower_mount"],
    )
    if move:
        source = next(o for o in z["analysis"]["flowers"] if o["flower_id"] == f["flower_id"])
        if f["center_distance"] < 0.70 * source["center_distance"]:
            return
        y0, y1 = a["coordinate_system"]["canvas_bounds"][1::2]
        if f["center"][1] - f["ry"] < y0 or f["center"][1] + f["ry"] > y1:
            return
        ds = [fm._circular_distance(near, orig["root_s"])]
    else:
        ds = sorted(
            {round(fm._circular_distance(near, p["s"]), 9) for p in a["backbone"]["samples"]},
            key=lambda d: abs(d - pol["preferred_arc_distance"]),
        )
    for arc in ds:
        if not lo <= arc <= hi:
            continue
        policy = {
            **pol,
            "minimum_arc_distance_from_nearest_flower_mount": max(lo, arc - 1e-8),
            "maximum_arc_distance_from_nearest_flower_mount": min(hi, arc + 1e-8),
        }
        local = {"initial_layout_constraints": {"sw3_remote_terminal_support": policy}}
        try:
            cand = fm._build_sw3_mounts({**a, "flowers": [f]}, local)[0]
        except fm.FlowerMountingError:
            continue
        if (cand["root"] == orig["root"]) != move:
            continue
        if (
            cand["geometry"]["root_to_contact_chord"]
            < pol["minimum_root_to_flower_boundary_reach"]
        ):
            continue
        if supported(a, f, orig, cand, rest):
            yield cand


def choices(z, pid, f, orig, move=False):
    role = mechanism(pid)
    if role == "remote_tangent_underside":
        yield from tangent(z, pid, f, orig, move)
    elif role == "valley_flank_support" and not move:
        yield from valley(z, pid, f, orig)
    # Axis integration has no carriers and authored roots have no free reassignment.
