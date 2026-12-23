"""Construct a local layout edit on one of the six single-wave prototypes."""
import argparse, sys, csv, json, random
from pathlib import Path
from copy import deepcopy
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from conditions import NS, export_maps


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def configure(structvine):
    """Read the base layouts and index donors sharing each vine."""
    global tr, groups, ids, records, lib, FlowerReserve, BackboneSample, pa, place, mount, crosses, ptseg, export_asset
    code = structvine / "code"
    assets = structvine / "data" / "structural_assets"
    if not (code / "package_paths.py").is_file() or not (assets / "case_records.json").is_file():
        raise FileNotFoundError(
            "Pass the extracted StructVine root containing code/ and data/structural_assets/."
        )
    sys.path.insert(0, str(code))
    import package_paths  # Registers the geometry modules distributed with StructVine.
    import clearance as lib
    from strict_p0_v2 import FlowerReserve, BackboneSample
    import prototype_analysis as pa, flower_placement_v1 as place, flower_mounting_v1 as mount
    from asset_export import export_asset
    from evaluate_formal_cases import (
        _proper_intersection as crosses,
        _point_segment_distances as ptseg,
    )

    tr = {}
    groups = defaultdict(list)
    ids = {}
    with (ROOT / "configs" / "layouts.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            key = r["asset"]
            folder = assets / "assets" / key
            tr[key] = dict(
                prototype=r["prototype"],
                height=int(r["height"]),
                width=1024,
                svg_source=folder / "render_input.svg",
                geometry_source=folder / "structure.json",
            )
            ids[key] = {"skeleton": r["vine"]}
            groups[r["vine"]].append(key)
    records = {
        r["asset_id"]: r
        for r in reversed(read_json(assets / "case_records.json"))
        if r["asset_id"] in tr
    }


MIN_ROOT_SHIFT = 25.0
ROOT_PROTOS = ("SW1-A", "SW1-B", "SW3-A")


def size(k):
    return 1024, tr[k]["height"]


@lru_cache(None)
def get(k):
    return read_json(tr[k]["geometry_source"])


@lru_cache(None)
def frame(k):
    vb = tuple(map(float, ET.parse(tr[k]["svg_source"]).getroot().attrib["viewBox"].split()))
    return vb, 1024 / vb[2]


def pts(a):
    return np.array(a, dtype=float)


def norm(a):
    return float(np.linalg.norm(a))


def units(z):
    return z["selection"]["selected_candidates"]


def flowers(z):
    return z["analysis"]["flowers"]


def mounts(z):
    return z["flower_mount_plan"]["mounts"]


def back(z):
    return z["analysis"]["backbone"]["samples"]


def shape(u):
    return tuple(sorted((c["level"], tuple(map(tuple, c["centerline"]))) for c in u["curves"]))


def combo(us):
    return frozenset(map(shape, us))


def axis(z):
    return tuple((tuple(f["center"]), f["rx"], f["ry"]) for f in flowers(z))


def mountsgeom(z):
    return tuple((m["flower_id"], tuple(map(tuple, m["centerline"]))) for m in mounts(z))


def path(z):
    return tuple(tuple(p["point"]) for p in back(z))


def inside(ell, x, pad=1):
    return (
        np.sum(((x - pts(ell["center"])) / pts([ell["rx"], ell["ry"]])) ** 2, axis=-1)
        < pad * pad - 2e-6
    )


def shift(x, s):
    return x + [s, 0]


def expanded(paths):
    return [shift(p, d) for p in paths for d in (-1, 0, 1)]


def sample(a, dist=0.004):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    q = np.linspace(0, s[-1], int(s[-1] / dist) + 2)
    return np.column_stack([np.interp(q, s, v) for v in a.T])


def view(k, x, pad=0.006):
    (a, b, w, h), _ = frame(k)
    return (
        x[:, 0].min() > a + 1 + pad
        and x[:, 0].max() < a + w - 1 - pad
        and x[:, 1].min() > b + pad
        and x[:, 1].max() < b + h - pad
    )


def direct(a, b):
    return ptseg(a, b[:-1], b[1:]).min()


@lru_cache(maxsize=36)
def scene(k, fid):
    """Include neighboring repeats while checking clearance at the two seams."""
    z = get(k)
    p = pts(path(z))
    others = expanded(
        [pts(c["centerline"]) for u in units(z) for c in u["curves"]]
        + [pts(m["centerline"]) for m in mounts(z) if m["flower_id"] != fid]
    )
    vine = np.concatenate((shift(p[:-1], -1), p, shift(p[1:], 1)))
    return vine, cKDTree(sample(vine)), others, cKDTree(np.vstack([sample(x) for x in others]))


def legal_stem(k, f, m):
    l = pts(m["centerline"])
    if not view(k, l) or not np.isfinite(l).all():
        return False
    b, bt, others, ot = scene(k, f["flower_id"])
    if direct(l[:1], b) > 0.0001 or crosses(l[1:], b):
        return False
    if norm(l[-1] - l[0]) < 0.06:
        return False
    if np.min(np.sum(np.diff(l, axis=0)[:-1] * np.diff(l, axis=0)[1:], axis=-1)) < 0:
        return False
    q = sample(l)
    # SW3 stems leave their root tangentially. Test clearance once the new stem
    # separates, while retaining the full curve intersection check above.
    free = q[6:]
    if m["morphology_family"] == mount.FAMILY_SW3:
        free = free[np.linalg.norm(free - l[0], axis=1) > 0.070]
    if len(free) == 0 or bt.query(free)[0].min() < 0.009 or ot.query(q)[0].min() < 0.012:
        return False
    if any(crosses(l, o) for o in others):
        return False
    for a in flowers(get(k)):
        own = a["flower_id"] == f["flower_id"]
        e = f if own else a
        for i in (-1, 0, 1):
            if np.any(inside(e, shift(l[:-1] if own else l, i), 1.0 if own else 1.08)):
                return False
    if (
        abs(norm((l[-1] - pts(m["flower_center_periodic"])) / pts([f["rx"], f["ry"]])) - 1)
        > 0.0001
    ):
        return False
    return True


def moved_flower_ok(k, f):
    c = pts(f["center"])
    a = pts([f["rx"], f["ry"]])
    if not view(k, np.array([c - a, c + a]), 0.013):
        return False
    b, _, others, _ = scene(k, f["flower_id"])
    if np.any(inside(f, b[::1], 0.24)):
        return False
    for o in others:
        if np.any(inside(f, o, 1.12)):
            return False
    for e in flowers(get(k)):
        for d in [-1, 0, 1]:
            if e["flower_id"] == f["flower_id"] and d == 0:
                continue
            if norm((shift(pts(e["center"]), d) - c) / (a + [e["rx"], e["ry"]])) < 1.07:
                return False
    return True


def shifts_for(k, fid):
    """Propose one flower center at a time using the original placement model."""
    z = get(k)
    pr = tr[k]["prototype"]
    if not pr.startswith("SW3-"):
        raise ValueError("Moving flowers requires a tangential support")
    obj = SimpleNamespace(
        backbone_samples=tuple(
            BackboneSample(p["s"], tuple(p["point"]), tuple(p["tangent"])) for p in back(z)
        ),
        flowers=tuple(
            FlowerReserve(f["flower_id"], tuple(f["center"]), f["rx"], f["ry"]) for f in flowers(z)
        ),
    )
    i = next(i for i, f in enumerate(obj.flowers) if f.flower_id == fid)
    anchors = [place._anchor(obj, f) for f in obj.flowers]
    names = (
        ["anchor_shift", "normal_standoff", "tangent_bias"]
        if len(anchors) == 1
        else ["group_shift", "pair_spread", "height_stagger", "group_standoff", "asymmetry"]
    )
    gen = place._single_centers if len(anchors) == 1 else place._pair_centers
    # Preserve the seed string used for the released training layouts.
    rng = random.Random("aug_separate_20261216_" + k + fid)
    res = []
    for _ in range(90):
        state = {n: rng.uniform(-1, 1) for n in names}
        scale = max(map(abs, state.values()))
        state = {n: v / scale for n, v in state.items()}
        c = gen(obj, anchors, state, 1.0)[i]
        delta = pts(c) - pts(obj.flowers[i].center)
        L = norm(delta) * frame(k)[1]
        if 13 < L < 53:
            res.append((L, c))
    for L, c in sorted(res, reverse=True):
        f = flowers(z)[i]
        nf = {**f, "center": np.round(c, 9).tolist()}
        if not moved_flower_ok(k, nf):
            continue
        moved = SimpleNamespace(
            backbone_samples=obj.backbone_samples,
            flowers=(FlowerReserve(fid, c, f["rx"], f["ry"]),),
        )
        yield pa._flower_relations(moved)[0]


def check_pair(k, z):
    """Test stem crossings and branch-group separation before exporting the new unit."""
    rec = records[k]
    us = units(z)
    # Include both unchanged and changed stems in the four-decimal SVG check.
    printed = np.round(pts(path(z)), 4)
    for m in mounts(z):
        stroke = np.round(pts(m["centerline"]), 4)
        if any(crosses(stroke[1:], shift(printed, d)) for d in (-1, 0, 1)):
            return False
    threshold = float(lib.METRICS["minimum_full_unit_clearance." + rec["prototype_id"]])
    if lib.mixed_clearance(us) < threshold:
        return False
    if any(lib.unit_checks(u, z) is None for u in us):
        return False
    return True


def stem_edit(k, kind, prefer=0):
    """Keep one endpoint fixed and rebuild the flower support on the same vine."""
    import binding

    z = get(k)
    pid = records[k]["prototype_id"]
    if kind == "reconnect" and tr[k]["prototype"] not in ROOT_PROTOS:
        return
    for i in np.roll(np.arange(len(mounts(z))), -prefer):
        i = int(i)
        m = mounts(z)[i]
        fid = m["flower_id"]
        a = next(j for j, f in enumerate(flowers(z)) if f["flower_id"] == fid)
        f = flowers(z)[a]
        if kind == "move":

            def proposals():
                for nf in shifts_for(k, fid):
                    for mm in binding.choices(z, pid, nf, m, True):
                        if legal_stem(k, nf, mm):
                            yield nf, mm

        else:

            def proposals():
                options = []
                for mm in binding.choices(z, pid, f, m):
                    delta = norm(pts(mm["root"]) - pts(m["root"])) * frame(k)[1]
                    if delta < MIN_ROOT_SHIFT or not legal_stem(k, f, mm):
                        continue
                    options.append((delta, mm))
                for _, mm in sorted(options, key=lambda v: -v[0]):
                    yield f, mm

        for nf, mm in proposals():
            y = deepcopy(z)
            flowers(y)[a] = nf
            mounts(y)[i] = mm
            if not check_pair(k, y):
                continue
            return y


def branch_edit(k):
    """Swap a complete branch group while keeping flower and support geometry fixed."""
    z = get(k)
    us = units(z)
    group = groups[ids[k]["skeleton"]]
    original = {combo(units(get(v))) for v in group}
    opts = []
    for donor in group:
        if k == donor:
            continue
        alt = get(donor)
        if path(z) != path(alt) or axis(z) != axis(alt) or mountsgeom(z) != mountsgeom(alt):
            continue
        for i, u in enumerate(us):
            a = pts(lib.primary(u))
            others = us[:i] + us[i + 1 :]
            for b in units(alt):
                q = pts(lib.primary(b))
                d = norm(a[0] - q[0])
                tip = norm(a[-1] - q[-1])
                if (
                    tip < 0.095
                    or d > 0.175
                    or not view(k, a)
                    or not all(view(k, pts(c["centerline"])) for c in b["curves"])
                ):
                    continue
                if any(t["branch_unit_id"] == b["branch_unit_id"] for t in others):
                    continue
                signature = combo(others + [b])
                if len(signature) != len(us) or signature in original:
                    continue
                score = (
                    tip
                    - 0.48 * d
                    + 0.3
                    * min(
                        float(u["curves"][0]["actual_length"]),
                        float(b["curves"][0]["actual_length"]),
                    )
                )
                opts.append((score, i, b))
    for _, i, b in sorted(opts, key=lambda x: -x[0]):
        y = deepcopy(z)
        units(y)[i] = deepcopy(b)
        if not check_pair(k, y):
            continue
        return y


def export(k, z, kind, folder):
    rec = records[k]
    folder.mkdir(exist_ok=True, parents=True)
    export_asset(
        folder,
        z["analysis"],
        z["flower_mount_plan"],
        z["selection"],
        {
            **rec["generation_parameters"],
            "prototype_id": rec["prototype_id"],
            "source_case": kind + "-" + k,
            "backbone_variant_id": rec["backbone_variant"],
        },
    )
    # Keep both versions in the same frame, even when the edited flower moves.
    orig = ET.parse(tr[k]["svg_source"]).getroot()
    path = folder / "render_input.svg"
    tree = ET.parse(path)
    rt = tree.getroot()
    for name in ("viewBox", "width", "height"):
        rt.set(name, orig.get(name))
    rt.find(NS + "rect").attrib.update(orig.find(NS + "rect").attrib)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    export_maps(path, folder, size(k)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structvine", type=Path, required=True)
    parser.add_argument("--asset", required=True, help="StructVine asset in configs/layouts.csv")
    parser.add_argument("--edit", choices=("branch", "move", "reconnect"), required=True)
    parser.add_argument(
        "--prefer",
        type=int,
        choices=(0, 1),
        default=0,
        help="Which support to try first in a two-flower unit",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure(args.structvine.resolve())
    k = args.asset
    if k not in tr:
        parser.error("Choose an asset from configs/layouts.csv")
    proto = tr[k]["prototype"]
    if args.edit == "move" and not proto.startswith("SW3-"):
        parser.error("Use SW3-A or SW3-B for flower movement")
    if args.edit == "reconnect" and proto not in ROOT_PROTOS:
        parser.error("Use SW1-A, SW1-B or SW3-A for root relocation")
    z = get(k)
    if any(not 0 <= m["root"][0] <= 1 for m in mounts(z)):
        parser.error("Choose a unit with all root positions in the central repeat")
    ans = branch_edit(k) if args.edit == "branch" else stem_edit(k, args.edit, args.prefer)
    if not ans:
        parser.error("No admissible change for this unit. Choose another asset of the same type.")
    new = ans
    if path(z) != path(new):
        raise ValueError("Main vine changed")
    export_maps(tr[k]["svg_source"], args.out / "before", size(k)[1])
    export(k, new, args.edit, args.out / "after")
    print("Wrote paired maps to", args.out)


if __name__ == "__main__":
    main()
