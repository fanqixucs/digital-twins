"""Close-up wrist-camera measurement of an empty bore or hex-pocket mouth.

Input fixture_pose is (x, y, yaw), metres/radians in base_link, as returned by
perception.fit_fixture. It selects the named seat within a 12 mm neighbourhood.
Fit the mouth and chamfer throat at their respective known heights; reject
inconsistent fits instead of confusing a cavity floor/shadow for the opening.
If direct fitting fails, register visible neighbouring openings and verify a
recess at the inferred target centre before accepting the rigid-fixture fit.
Output is (seat x, seat y, flat-normal yaw); hex yaw is modulo 60 degrees,
represented nearest the prior. Circular bores retain the fixture's prior yaw.
None means the rim is not sufficiently visible or the measurement is ambiguous.

No simulator, weights, or policy state is used. Call before the held part covers
the opening, with the calibrated wrist camera 0.15--0.25 m above the top face.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import geom

SEARCH = .012
SIXTY = math.pi / 3


def _prior(seat, fixture):
    x, y, yaw = fixture
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = seat["local_xy"]
    return np.array([x + c * lx - s * ly, y + s * lx + c * ly,
                     yaw + seat["flat_normal_yaw_rel"]])


def _shape(seat, yaw, per_side=20):
    """Mouth at top_z, not the smaller/deeper bore or pocket wall."""
    if seat["kind"] == "hole_vertical":
        a = np.arange(120) * (2 * math.pi / 120)
        normals = np.column_stack((np.cos(a), np.sin(a)))
        return normals * (seat["diameter"] / 2 + seat["chamfer"]), normals, np.arange(120) // 20
    a = yaw + np.arange(6) * SIXTY
    normals = np.repeat(np.column_stack((np.cos(a), np.sin(a))), per_side, axis=0)
    tangent = np.column_stack((-normals[:, 1], normals[:, 0]))
    apothem = seat["across_flats"] / 2 + seat["chamfer"]
    along = np.tile(np.linspace(-.85, .85, per_side), 6) * apothem / math.sqrt(3)
    return apothem * normals + along[:, None] * tangent, normals, np.repeat(np.arange(6), per_side)


def _sample(image, uv):
    uv = np.asarray(uv, np.float32)
    return cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT).reshape(uv.shape[:-1])


def _edges(rgb, T, f, z, centre, radius):
    """Subpixel gradient ridges projected onto the actual mouth plane."""
    reach = radius + SEARCH + .004
    corners = np.asarray(centre) + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * reach
    bounds, depth = geom.project(T, f, np.column_stack((corners, np.full(4, z))))
    if (depth <= 0).any():
        return np.empty((0, 2)), np.empty((0, 2))
    x0, y0 = np.maximum(np.floor(bounds.min(axis=0)).astype(int) - 3, [0, 0])
    x1, y1 = np.minimum(np.ceil(bounds.max(axis=0)).astype(int) + 4, [640, 360])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    grey = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    grey = cv2.GaussianBlur(grey, (3, 3), .65)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.hypot(gx, gy)
    yy, xx = np.indices(grey.shape, dtype=np.float32)
    unit = np.stack((gx, gy), axis=-1) / np.maximum(mag[..., None], 1e-6)
    uv = np.stack((xx, yy), axis=-1)
    lo, hi = _sample(mag, uv - unit), _sample(mag, uv + unit)
    keep = (mag >= lo) & (mag > hi) & (mag > 2.0)
    # The calibrated pinhole principal point is (320,180). Raster pixel centres
    # lie at index + 0.5; omitting this gives a systematic ~0.35--0.58 mm shift.
    offset = np.clip(.5 * (lo - hi) / np.minimum(lo - 2 * mag + hi, -1e-6), -.5, .5)
    keep[:2] = keep[-2:] = False
    keep[:, :2] = keep[:, -2:] = False
    points_uv = (uv + offset[..., None] * unit)[keep] + [x0 + .5, y0 + .5]
    points = geom.to_plane(T, f, points_uv, z)[:, :2]
    keep_local = np.linalg.norm(points - centre, axis=1) < radius + SEARCH + .003
    return points[keep_local], points_uv[keep_local]


def _fit(rgb, joint_pos, seat_name, fixture_pose, *, throat=False, stats=None):
    seat = geom.G()["seats_in_fixture_frame"].get(seat_name)
    if seat is None or seat["kind"] not in ("hole_vertical", "hex_pocket"):
        return None
    if throat:
        seat = dict(seat, top_z=seat["top_z"] - seat["chamfer"], chamfer=0.)
    rgb, q, fixture = np.asarray(rgb), np.asarray(joint_pos, float), np.asarray(fixture_pose, float)
    if rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8 or q.shape != (6,) or fixture.shape != (3,):
        return None
    if not np.isfinite(q).all() or not np.isfinite(fixture).all():
        return None
    prior = _prior(seat, fixture)
    T, f = geom.wrist_camera(q), geom.focal("wrist")
    height = T[2, 3] - seat["top_z"]
    # Allow a little pose/height tolerance, but reject grazing views and survey images.
    if not .12 <= height <= .30 or T[2, 2] < math.cos(math.radians(30)):
        return None
    hexagon = seat["kind"] == "hex_pocket"
    base, _, _ = _shape(seat, prior[2])
    radius = float(np.max(np.linalg.norm(base, axis=1)))
    edge, _ = _edges(rgb, T, f, seat["top_z"], prior[:2], radius)
    if len(edge) < 30:
        return None
    # Work in mm around the prior for stable optimisation tolerances.
    edge = (edge - prior[:2]) * 1000
    tree = cKDTree(edge)
    # A small metric distance image makes the coarse search cheap; only the
    # final subpixel fit uses exact nearest neighbours of the original ridges.
    step = .25  # mm, coarse search only
    extent = math.ceil(radius * 1000 + SEARCH * 1000 + 5)
    size = int(2 * extent / step) + 1
    raster = np.ones((size, size), np.uint8)
    ij = np.rint((edge + extent) / step).astype(int)
    raster[ij[:, 1], ij[:, 0]] = 0
    distance_image = cv2.distanceTransform(raster, cv2.DIST_L2, 5) * step
    grid = np.arange(-12, 12.01, 2)
    offsets = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    best, score = None, float("inf")
    for dyaw in (np.radians(np.arange(-8, 8.01, 2)) if hexagon else [0.]):
        pts, _, _ = _shape(seat, prior[2] + dyaw)
        candidates = offsets[:, None, :] + 1000 * pts
        dist = _sample(distance_image, (candidates + extent) / step)
        scores = np.mean(np.minimum(dist, 2.5)**2, axis=1)
        i = int(np.argmin(scores))
        if scores[i] < score:
            score, best = float(scores[i]), np.r_[offsets[i], dyaw]
    cur = best
    for _ in range(8):
        pts, normals, groups = _shape(seat, prior[2] + cur[2], per_side=32)
        model = 1000 * pts + cur[:2]
        distances, index = tree.query(model)
        valid = distances < 1.6
        if valid.sum() < 30:
            return None
        ids = np.unique(index[valid])
        observed = edge[ids]
        if hexagon:
            # Assign observations to their closest flat; do not fit corner/chamfer diagonals.
            a = prior[2] + cur[2] + np.arange(6) * SIXTY
            ns = np.column_stack((np.cos(a), np.sin(a)))
            flat = np.argmax((observed - cur[:2]) @ ns.T, axis=1)
            apothem = 1000 * (seat["across_flats"] / 2 + seat["chamfer"])
            def residual(p):
                angles = prior[2] + p[2] + flat * SIXTY
                n = np.column_stack((np.cos(angles), np.sin(angles)))
                return np.sum((observed - p[:2]) * n, axis=1) - apothem
            fit = least_squares(residual, cur, loss="soft_l1", f_scale=.3,
                                bounds=([-14, -14, -.20], [14, 14, .20]), max_nfev=40)
            updated = fit.x
        else:
            r = 1000 * (seat["diameter"] / 2 + seat["chamfer"])
            def residual(p):
                return np.linalg.norm(observed - p, axis=1) - r
            fit = least_squares(residual, cur[:2], loss="soft_l1", f_scale=.3,
                                bounds=([-14, -14], [14, 14]), max_nfev=40)
            updated = np.r_[fit.x, 0.]
        change = np.linalg.norm(updated - cur)
        cur = updated
        if change < .002:
            break
    pts, normals, groups = _shape(seat, prior[2] + cur[2])
    dist, _ = tree.query(1000 * pts + cur[:2])
    supported = dist < .85
    coverage = float(supported.mean())
    sectors = [float(supported[groups == i].mean()) for i in range(6)]
    if stats is not None:
        stats.update(coverage=coverage, sectors=sectors, distances=dist.tolist(), coarse_score=score)
    if coverage < .55 or sum(v > .35 for v in sectors) < 4 or np.linalg.norm(cur[:2]) > SEARCH * 1000:
        return None
    xy = prior[:2] + cur[:2] / 1000
    # Reject silhouettes of robot/parts: the outside of a mouth must be cyan PLA.
    outer = pts + .002 * normals + xy
    uv, depth = geom.project(T, f, np.column_stack((outer, np.full(len(outer), seat["top_z"]))))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cyan = ((hsv[..., 0] >= 80) & (hsv[..., 0] <= 110) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 35)).astype(np.float32)
    outside = _sample(cyan, (uv - .5).reshape(-1, 1, 2)).ravel()
    if (depth <= 0).any() or np.mean(outside > .7) < .75:
        return None
    return (float(xy[0]), float(xy[1]), float(prior[2] + cur[2]))


def _direct(rgb, joint_pos, seat_name, fixture_pose):
    """Measure both boundaries of one opening, without using other seats."""
    try:
        outer_stats, inner_stats = {}, {}
        outer = _fit(rgb, joint_pos, seat_name, fixture_pose, stats=outer_stats)
        inner = _fit(rgb, joint_pos, seat_name, fixture_pose, throat=True, stats=inner_stats)
        oc, ic = outer_stats.get("coverage", 0.), inner_stats.get("coverage", 0.)
        if outer is not None and inner is not None:
            agreement = np.linalg.norm(np.asarray(outer[:2]) - inner[:2])
            if agreement <= .0008 and max(oc, ic) >= .72:
                # Two independent planes agreeing is stronger evidence than a high
                # score on one ring, which may actually be a shadow or cavity floor.
                if abs(oc - ic) > .20:
                    return inner if ic > oc else outer
                yaw = outer[2] + ((inner[2] - outer[2] + SIXTY / 2) % SIXTY - SIXTY / 2) / 2
                return ((outer[0] + inner[0]) / 2, (outer[1] + inner[1]) / 2, float(yaw))
            if seat_name.startswith("bore") and ic >= .90 and oc < .75:
                return inner
            return None
        if outer is not None and oc >= .90:
            return outer
        if inner is not None:
            if ic >= .90 and seat_name.startswith("bore"):
                return inner
            if ic >= .95 and min(inner_stats.get("sectors", [0.])) >= .7:
                return inner
        return None
    except (ValueError, TypeError, KeyError, cv2.error, np.linalg.LinAlgError):
        return None


def _recess_visible(rgb, T, f, seat, xy, yaw):
    """Require a cyan recess at a centre inferred from neighbouring openings."""
    outer, normals, _ = _shape(seat, yaw)
    uv, depth = geom.project(T, f, np.column_stack((xy + outer + .002 * normals,
                                                   np.full(len(outer), seat["top_z"]))))
    # Filled mouth polygon includes the dark walls, even for a bright pocket floor.
    if seat["kind"] == "hex_pocket":
        a = yaw + math.pi / 6 + np.arange(6) * SIXTY
        radius = seat["across_flats"] / math.sqrt(3)
        inside = np.column_stack((np.cos(a), np.sin(a))) * radius
    else:
        a = np.arange(60) * 2 * math.pi / 60
        inside = np.column_stack((np.cos(a), np.sin(a))) * seat["diameter"] / 2
    inner_uv, _ = geom.project(T, f, np.column_stack((xy + inside,
                                  np.full(len(inside), seat["top_z"] - seat["chamfer"]))))
    if (depth <= 0).any() or (inner_uv.min(0) < [3, 3]).any() or (inner_uv.max(0) > [637, 357]).any():
        return False
    mask = np.zeros((360, 640), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(inner_uv - .5).astype(np.int32), 1)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cyan = ((hsv[..., 0] >= 80) & (hsv[..., 0] <= 110) & (hsv[..., 1] >= 70)).astype(np.float32)
    core = mask.astype(bool)
    if core.sum() < 30 or cyan[core].mean() < .70:
        return False
    outside_cyan = _sample(cyan, (uv - .5).reshape(-1, 1, 2)).ravel()
    value = hsv[..., 2].astype(np.float32)
    outside_value = _sample(value, (uv - .5).reshape(-1, 1, 2)).ravel()
    return (np.mean(outside_cyan > .7) >= .75 and
            np.median(outside_value) - np.percentile(value[core], 15) >= 8)


def _from_neighbours(rgb, q, seat_name, fixture):
    seats = geom.G()["seats_in_fixture_frame"]
    seat = seats.get(seat_name)
    if seat is None or seat["kind"] not in ("hole_vertical", "hex_pocket"):
        return None
    T, f = geom.wrist_camera(q), geom.focal("wrist")
    prior = _prior(seat, fixture)
    local, measured = [], []
    # Prefer large circular bores, which have strong rims and are fast to fit.
    order = ["bore_m24", "bore_m30", "hex_m36", "hex_m24", "hex_m30"]
    for name in order:
        if name == seat_name:
            continue
        neighbour = seats[name]
        guess = _prior(neighbour, fixture)
        uv, depth = geom.project(T, f, [[*guess[:2], neighbour["top_z"]]])
        if depth[0] <= 0 or not (15 < uv[0, 0] < 625 and 15 < uv[0, 1] < 345):
            continue
        answer = _direct(rgb, q, name, fixture)
        if answer is None:
            continue
        local.append(neighbour["local_xy"])
        measured.append(answer[:2])
        if len(measured) < 2:
            continue
        a, b = np.asarray(local), np.asarray(measured)
        ac, bc = a - a.mean(0), b - b.mean(0)
        yaw = math.atan2(np.sum(ac[:, 0] * bc[:, 1] - ac[:, 1] * bc[:, 0]), np.sum(ac * bc))
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        translation = b.mean(0) - R @ a.mean(0)
        residual = np.linalg.norm(a @ R.T + translation - b, axis=1)
        xy = translation + R @ seat["local_xy"]
        span = np.max(np.linalg.norm(a[:, None] - a[None], axis=2))
        lever = np.linalg.norm(np.asarray(seat["local_xy"]) - a.mean(0))
        angle_change = (yaw - fixture[2] + math.pi) % (2 * math.pi) - math.pi
        if (span < .055 or lever > 1.6 * span or residual.max() > .00035 or
                np.linalg.norm(xy - prior[:2]) > SEARCH or abs(angle_change) > math.radians(8)):
            continue
        flat_yaw = fixture[2] if seat["kind"] == "hole_vertical" else fixture[2] + angle_change + seat["flat_normal_yaw_rel"]
        if _recess_visible(rgb, T, f, seat, xy, flat_yaw):
            return float(xy[0]), float(xy[1]), float(flat_yaw)
    return None


def refine_seat(rgb, joint_pos, seat_name, fixture_pose) -> tuple[float, float, float] | None:
    """Measure the named empty seat; None means no supported local correction.

    If its rim is weak, use two independently measured neighbouring openings to
    register the rigid fixture, and require visible recess evidence at the target.
    """
    try:
        rgb, q, fixture = np.asarray(rgb), np.asarray(joint_pos, float), np.asarray(fixture_pose, float)
        if rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8 or q.shape != (6,) or fixture.shape != (3,):
            return None
        if not np.isfinite(q).all() or not np.isfinite(fixture).all():
            return None
        direct = _direct(rgb, q, seat_name, fixture)
        if direct is not None:
            return direct
        return _from_neighbours(rgb, q, seat_name, fixture)
    except (ValueError, TypeError, KeyError, cv2.error, np.linalg.LinAlgError):
        return None
