"""Feasibility of a changed branch group, including its adjacent repeats."""
from itertools import combinations
import numpy as np
import package_paths
from evaluate_formal_cases import (
    _curve_crosses_with_allowed_junction,
    _metric_parameters,
    _point_segment_distances,
    _polyline_distance,
    _proper_intersection,
)
from stage5_global_unit_selection import candidate_pair_crossings, candidate_pair_minimum_clearance

METRICS = _metric_parameters(package_paths.CODE / "inputs" / "metric_parameters.csv")
SHIFTS = tuple(float(v) for v in METRICS["repeat_shifts_checked"].split(";"))
GHOST_SHIFTS = tuple(shift for shift in SHIFTS if shift)


def primary(unit):
    return next(c for c in unit["curves"] if c["level"] == "L1")["centerline"]


def unit_checks(unit, geometry):
    back = np.asarray([s["point"] for s in geometry["analysis"]["backbone"]["samples"]])
    supports = [np.asarray(m["centerline"]) for m in geometry["flower_mount_plan"]["mounts"]]
    curves = unit["curves"]
    points = {c["curve_id"]: np.asarray(c["centerline"]) for c in curves}
    shift_xy = [np.asarray([shift, 0.0]) for shift in SHIFTS]
    root_bound = 0.0
    for c in curves:
        line = points[c["curve_id"]]
        if c["level"] == "L1":
            root_error = min(
                _point_segment_distances(line[:1], (back + d)[:-1], (back + d)[1:]).min()
                for d in shift_xy
            )
            root_bound = max(root_bound, float(root_error))
            prefix = max(
                int(METRICS["l1_backbone_root_exclusion_min_points"]),
                int(len(line) * float(METRICS["l1_backbone_root_exclusion_fraction"])),
            )
            if any(_proper_intersection(line[prefix:], back + d) for d in shift_xy):
                return None
            free_line = line[int(METRICS["ordinary_flower_root_exclusion_points"]) :]
        else:
            parent = points.get(c["parent_curve_id"])
            if parent is None:
                return None
            root_error = _point_segment_distances(line[:1], parent[:-1], parent[1:]).min()
            root_bound = max(root_bound, float(root_error))
            touch = float(METRICS["l2_backbone_contact_tolerance"])
            if any(_polyline_distance(line, back + d) <= touch for d in shift_xy):
                return None
            free_line = line[1:]
        if any(_proper_intersection(free_line, s + d) for s in supports for d in shift_xy):
            return None
        for flower in geometry["analysis"]["flowers"]:
            center = np.asarray(flower["center"])
            axes = np.asarray(
                [
                    flower.get("protection_rx", flower["rx"]),
                    flower.get("protection_ry", flower["ry"]),
                ]
            )
            eps = float(METRICS["flower_region_intrusion_epsilon"])
            if any(
                np.any((((free_line - center - d) / axes) ** 2).sum(axis=1) < 1 - eps)
                for d in shift_xy
            ):
                return None
    # Centerlines are sampled polylines. Allow a subpixel discrepancy from the exact Bezier attachment.
    if root_bound > 0.001:
        return None
    for first, second in combinations(curves, 2):
        a, b = points[first["curve_id"]], points[second["curve_id"]]
        junction = None
        if first.get("parent_curve_id") == second["curve_id"]:
            junction = a[0]
        elif second.get("parent_curve_id") == first["curve_id"]:
            junction = b[0]
        tolerance = float(METRICS["parent_junction_exclusion_tolerance"])
        if _curve_crosses_with_allowed_junction(a, b, junction, tolerance):
            return None
    if candidate_pair_crossings(unit, unit, GHOST_SHIFTS):
        return None
    return root_bound


def mixed_clearance(units):
    if any(candidate_pair_crossings(a, b, SHIFTS) for a, b in combinations(units, 2)):
        return 0.0
    return min(
        (candidate_pair_minimum_clearance(a, b, SHIFTS) for a, b in combinations(units, 2)),
        default=0.0,
    )
