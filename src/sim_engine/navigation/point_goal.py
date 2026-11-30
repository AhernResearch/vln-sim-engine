"""Ground one selected pixel on reachable floor; no rendering, model call or movement."""

import numpy as np

from .safe_image import safe_floor_mask


class TargetRejected(ValueError):
    """The selection cannot become a leg goal; the message is safe to show a planner."""

    status = "invalid_target"

    def __init__(self, reason, private=None):
        super().__init__(reason)
        self.private = private or {}


class Unreachable(TargetRejected):
    status = "unreachable"


# safe_floor_mask rejection -> public reason.
REASONS = {
    "not connected to start": "that floor is not reachable from here",
    "insufficient endpoint clearance": "that spot is too close to obstacles",
}
NOT_FLOOR = "that spot is not on walkable floor"


def intrinsics(projection, width, height):
    """Pinhole K from a Habitat projection matrix, as in the collection camera record."""
    p = [[float(v) for v in row] for row in projection]
    return [[p[0][0] * width / 2, 0.0, (width - 1) / 2],
            [0.0, p[1][1] * height / 2, (height - 1) / 2],
            [0.0, 0.0, 1.0]]


def search_box(point, radius_px, width, height):
    """Normalized box around the point; at least one pixel on each side."""
    rx = max(radius_px, 1) * 1000 / (width - 1)
    ry = max(radius_px, 1) * 1000 / (height - 1)
    x, y = point
    return [max(0.0, x - rx), max(0.0, y - ry), min(1000.0, x + rx), min(1000.0, y + ry)]


def downward_box(point, half_width_px, max_down_px, width, height):
    """Normalized narrow vertical strip extending downward from ``point``."""
    rx = max(half_width_px, 1) * 1000 / (width - 1)
    dy = max(max_down_px, 1) * 1000 / (height - 1)
    x, y = point
    y0 = min(1000.0, max(0.0, float(y)))
    y1 = min(1000.0, y0 + dy)
    if y1 <= y0:
        return None
    return [max(0.0, x - rx), y0, min(1000.0, x + rx), y1]


def _result(px, py, x, y, goals, clearances, mode):
    return {
        "selected_pixel_xy": [px, py],
        "grounded_pixel_xy": [x, y],
        "snap_px": float(np.hypot(x - px, y - py)),
        "snap_dx_px": int(x - px),
        "snap_dy_px": int(y - py),
        "snap_mode": mode,
        "goal": goals[y, x].astype(float).tolist(),
        "clearance_m": float(clearances[y, x]),
    }


def ground_point(depth, k, sensor, start, mesh, guard, point, legs):
    """Two-stage bounded floor grounding for one selected pixel.

    Stage 1 picks the nearest safe floor pixel within ``legs.snap_radius``.
    If none qualifies and the click is not in the ceiling band (``point[1] >= downward_snap_min_y``),
    Stage 2 scans a narrow column strictly below ``point`` up to ``downward_snap_max`` of the
    image height and picks the highest (closest to the pointed landmark) reachable floor pixel.
    Raises ``TargetRejected`` with a planner-facing reason when no pixel qualifies.
    """
    depth = np.asarray(depth, dtype=float).squeeze()
    height, width = depth.shape
    px = round(point[0] * (width - 1) / 1000)
    py = round(point[1] * (height - 1) / 1000)
    radius = legs.snap_radius * (width - 1)
    mask, goals, clearances, stats = safe_floor_mask(
        depth, k, sensor, start, mesh, guard,
        horizontal_limit=legs.horizontal_limit_m, vertical_limit=legs.vertical_limit_m,
        slope_degrees=legs.slope_degrees, same_level=legs.same_level,
        bbox=search_box(point, radius, width, height),
    )
    ys, xs = np.nonzero(mask)
    distance = np.hypot(xs - px, ys - py)
    inside = distance <= max(radius, 0.5)
    if inside.any():
        best = int(np.argmin(np.where(inside, distance, np.inf)))
        return _result(px, py, int(xs[best]), int(ys[best]), goals, clearances, "radius")

    max_down = getattr(legs, "downward_snap_max", 0.0) * (height - 1)
    min_y = getattr(legs, "downward_snap_min_y", 250)
    if max_down > 0 and point[1] >= min_y:
        half_w = max(getattr(legs, "downward_snap_half_width", 0.04) * (width - 1), 1.0)
        bbox = downward_box(point, half_w, max_down, width, height)
        if bbox is not None:
            dmask, dgoals, dclearances, dstats = safe_floor_mask(
                depth, k, sensor, start, mesh, guard,
                horizontal_limit=legs.horizontal_limit_m, vertical_limit=legs.vertical_limit_m,
                slope_degrees=legs.slope_degrees, same_level=legs.same_level,
                bbox=bbox,
            )
            dys, dxs = np.nonzero(dmask)
            dy = dys - py
            dx = np.abs(dxs - px)
            valid = (dy > 0) & (dy <= max_down + 0.5) & (dx <= half_w + 0.5)
            if valid.any():
                # Closest vertically below the clicked landmark first, breaking ties horizontally.
                order = np.where(valid, dy * (width + 1.0) + dx, np.inf)
                best = int(np.argmin(order))
                return _result(px, py, int(dxs[best]), int(dys[best]), dgoals, dclearances, "downward")
            if dstats.get("visible_floor_candidates"):
                stats = dstats

    raise TargetRejected(rejection_reason(stats))


def rejection_reason(stats):
    if not stats.get("visible_floor_candidates"):
        return "that spot is not visible floor"
    counts = stats.get("rejection_counts") or {}
    common = max(counts, key=counts.get, default=None)
    return REASONS.get(common, NOT_FLOOR)
