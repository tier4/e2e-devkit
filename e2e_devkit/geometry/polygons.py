"""Polygons and polylines given as padded point lists, rings or edge lists, in torch."""

from __future__ import annotations

import torch

from e2e_devkit.geometry.segments import (
    MAX_POINT_SEGMENT_PAIRS,
    MIN_SEGMENT_M,
    crossing_parameters,
    segment_projection,
    segments_intersect,
)

#: How far off an edge `union_outline` probes whether the polygons cover each side of it.
OUTLINE_PROBE_M = 1e-3


def _edges(
    points: torch.Tensor, counts: torch.Tensor, closed: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the edge starts and ends `(N, P, 2)` of polylines `(N, P, 2)` with `counts` `(N,)` leading points, and which edges exist `(N, P)`.

    Edge `i` runs from point `i` to point `i + 1`; with `closed` the last runs back to the first.
    """
    index = torch.arange(points.shape[1], device=points.device)[None]
    following = index + 1
    if closed:
        following = torch.where(following < counts[:, None], following, torch.zeros_like(following))
    following = following.clamp(max=points.shape[1] - 1)
    ends = points.gather(1, following[..., None].expand_as(points))
    exists = index < (counts[:, None] if closed else counts[:, None] - 1)
    return points, ends, exists


def signed_area(points: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Return the signed areas `(N,)` of the rings through the first `counts` `(N,)` of points `(N, P, 2)` (closed implicitly), positive counter-clockwise."""
    # Measured from each ring's first vertex: at map coordinates the products of absolute
    # coordinates would cancel a small ring's area away.
    starts, ends, exists = _edges(points - points[:, :1], counts, closed=True)
    cross = starts[..., 0] * ends[..., 1] - ends[..., 0] * starts[..., 1]
    return 0.5 * torch.where(exists, cross, torch.zeros_like(cross)).sum(-1)


def self_intersects(
    points: torch.Tensor, counts: torch.Tensor, *, closed: bool, touching: bool
) -> torch.Tensor:
    """Return whether each polyline (or ring, when `closed`) through the first `counts` `(N,)` of points `(N, P, 2)` meets itself.

    Only edges that are not neighbours are compared. Touching counts; with `touching=False` only
    proper crossings do. Only the pairs of edges whose bounding boxes overlap (closed, so touching
    ones too) are tested.
    """
    starts, ends, exists = _edges(points, counts, closed)
    i = torch.arange(points.shape[1], device=points.device)
    first, second = i[None, :, None], i[None, None, :]
    apart = second >= first + 2
    if closed:
        # The last edge of a ring neighbours the first.
        apart = apart & ~((first == 0) & (second == counts[:, None, None] - 1))
    lower, upper = torch.minimum(starts, ends), torch.maximum(starts, ends)
    overlap = ((lower[:, :, None] <= upper[:, None]) & (lower[:, None] <= upper[:, :, None])).all(
        -1
    )
    row, a, b = (overlap & apart & exists[:, :, None] & exists[:, None, :]).nonzero(as_tuple=True)
    hit = segments_intersect(
        starts[row, a], ends[row, a], starts[row, b], ends[row, b], touching=touching
    )
    result = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    return result.index_fill(0, row[hit], True)


def ray_crossings(
    points: torch.Tensor, edge_starts: torch.Tensor, edge_ends: torch.Tensor
) -> torch.Tensor:
    """Return whether the ray from each point `(..., 2)` towards +x crosses each edge from `edge_starts` to `edge_ends` `(..., 2)`.

    Points and edges broadcast against each other. This is one step of the even-odd test of
    `points_in_polygons`. An edge collapsed to a point never crosses.
    """
    py = points[..., 1]
    ay, by = edge_starts[..., 1], edge_ends[..., 1]
    straddles = (ay > py) != (by > py)
    rise = by - ay
    run = edge_ends[..., 0] - edge_starts[..., 0]
    crossing_x = edge_starts[..., 0] + (py - ay) * run / torch.where(straddles, rise, 1.0)
    return straddles & (points[..., 0] < crossing_x)


def points_in_polygons(
    points: torch.Tensor, edge_starts: torch.Tensor, edge_ends: torch.Tensor
) -> torch.Tensor:
    """Return whether points `(..., 2)` lie inside polygons given by their edges `(..., E, 2)`, broadcast against each other, by an even-odd ray cast towards +x (`ray_crossings`).

    A polygon is any closed set of edges, holes and several rings included; padding edges
    collapsed to a point never cross. Interior points agree with shapely's ``within``; a
    point exactly on an edge may land either side.
    """
    return ray_crossings(points[..., None, :], edge_starts, edge_ends).sum(dim=-1) % 2 == 1


def polygons_containing(
    points: torch.Tensor,
    edge_starts: torch.Tensor,
    edge_ends: torch.Tensor,
    max_pairs: int = MAX_POINT_SEGMENT_PAIRS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return every pair of a point `(P, 2)` and a polygon, given by its edges `(M, E, 2)`, that contains it, as point and polygon indices `(K,)` ordered by point.

    Containment is `points_in_polygons`. Only polygons whose bounding box holds the point are ray
    cast, so many points against every lane of a map stay cheap; padding edges collapsed onto a
    vertex leave the box unchanged. Points are taken in chunks of at most `max_pairs` point-polygon
    pairs to bound memory.
    """
    low = torch.minimum(edge_starts, edge_ends).amin(-2)
    high = torch.maximum(edge_starts, edge_ends).amax(-2)
    empty = torch.empty(0, dtype=torch.long, device=points.device)
    found_points, found_polygons = [empty], [empty]
    chunk = max(1, max_pairs // max(1, low.shape[0]))
    for offset in range(0, points.shape[0], chunk):
        part = points[offset : offset + chunk]
        near = ((part[:, None] >= low[None]) & (part[:, None] <= high[None])).all(-1)
        point, polygon = near.nonzero(as_tuple=True)
        inside = points_in_polygons(part[point], edge_starts[polygon], edge_ends[polygon])
        found_points.append(point[inside] + offset)
        found_polygons.append(polygon[inside])
    return torch.cat(found_points), torch.cat(found_polygons)


def segments_intersect_rings(
    starts: torch.Tensor, ends: torch.Tensor, rings: torch.Tensor
) -> torch.Tensor:
    """Return whether segments `(..., 2)` cross an edge of the closed rings `(..., V, 2)` (a box's corners, say) or lie inside them."""
    edge_starts, edge_ends = rings, rings.roll(-1, dims=-2)
    crosses = segments_intersect(
        starts[..., None, :], ends[..., None, :], edge_starts, edge_ends
    ).any(dim=-1)
    return crosses | points_in_polygons(starts, edge_starts, edge_ends)


def polygon_edges(
    points: torch.Tensor, counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the edge starts and ends `(N, P, 2)` of the rings through the first `counts` `(N,)` of points `(N, P, 2)`, and which edges exist `(N, P)`.

    The last edge closes back to the first. Padding edges are collapsed onto their start, so they
    never cross a ray.
    """
    starts, ends, exists = _edges(points, counts, closed=True)
    return starts, torch.where(exists[..., None], ends, starts), exists


def polygons_distance(
    points: torch.Tensor,
    edge_starts: torch.Tensor,
    edge_ends: torch.Tensor,
    edge_valid: torch.Tensor,
) -> torch.Tensor:
    """Return the distance `(..., Q)` from each point `(..., Q, 2)` to the union of polygons given by their edges `(..., M, E, 2)`.

    `edge_valid` `(..., M, E)` marks the real edges (`polygon_edges`). The distance is zero inside any
    polygon (even-odd, `points_in_polygons`), else the distance to the nearest valid edge.

    A polygon is measured only when its bounding-box distance (a lower bound) is at most the
    smallest distance to a bounding box's farthest corner (an upper bound), which keeps the result
    exact. Edges are measured only for points inside none of them. Points, point-polygon pairs and
    point-edge pairs are taken in chunks of at most `MAX_POINT_SEGMENT_PAIRS` to bound memory.
    """
    batch = points.shape[:-2]
    points = points.reshape(-1, *points.shape[-2:])
    starts = edge_starts.reshape(-1, *edge_starts.shape[-3:])
    ends = edge_ends.reshape(-1, *edge_ends.shape[-3:])
    valid = edge_valid.reshape(-1, *edge_valid.shape[-2:])
    scenes, count = points.shape[:2]
    hidden = ~valid[..., None]
    low = torch.minimum(
        starts.masked_fill(hidden, torch.inf), ends.masked_fill(hidden, torch.inf)
    ).amin(-2)
    high = torch.maximum(
        starts.masked_fill(hidden, -torch.inf), ends.masked_fill(hidden, -torch.inf)
    ).amax(-2)
    present = valid.any(-1)[:, None]
    found: list[tuple[torch.Tensor, ...]] = []
    step = max(1, MAX_POINT_SEGMENT_PAIRS // max(1, scenes * low.shape[1]))
    for first in range(0, count, step):
        point = points[:, first : first + step, None]
        gap = torch.maximum(low[:, None] - point, point - high[:, None]).clamp_min(0.0)
        lower = torch.linalg.vector_norm(gap, dim=-1).masked_fill(~present, torch.inf)
        reach = torch.maximum(point - low[:, None], high[:, None] - point)
        upper = torch.linalg.vector_norm(reach, dim=-1).masked_fill(~present, torch.inf)
        candidate = present & (lower <= upper.amin(-1, keepdim=True))
        scene, index, polygon = candidate.nonzero(as_tuple=True)
        found.append((scene, index + first, polygon, lower[scene, index, polygon] == 0.0))
    scene, index, polygon, boxed = (torch.cat(part) for part in zip(*found, strict=True))
    row = scene * count + index
    chunk = max(1, MAX_POINT_SEGMENT_PAIRS // max(1, starts.shape[2]))
    inside = torch.zeros(scenes * count, dtype=torch.bool, device=points.device)
    boxed_pairs = boxed.nonzero().flatten()
    for first in range(0, len(boxed_pairs), chunk):
        part = boxed_pairs[first : first + chunk]
        crossings = ray_crossings(
            points[scene[part], index[part]][:, None],
            starts[scene[part], polygon[part]],
            ends[scene[part], polygon[part]],
        )
        inside[row[part][crossings.sum(-1) % 2 == 1]] = True
    open_pair = ~inside[row]
    scene, index, polygon, row = (
        scene[open_pair],
        index[open_pair],
        polygon[open_pair],
        row[open_pair],
    )
    nearest = points.new_full((scenes * count,), torch.inf)
    for first in range(0, len(row), chunk):
        pairs = slice(first, first + chunk)
        _, distance = segment_projection(
            points[scene[pairs], index[pairs]][:, None],
            starts[scene[pairs], polygon[pairs]],
            ends[scene[pairs], polygon[pairs]],
        )
        distance = distance[:, 0].masked_fill(~valid[scene[pairs], polygon[pairs]], torch.inf)
        nearest = nearest.scatter_reduce(0, row[pairs], distance.amin(-1), reduce="amin")
    return nearest.masked_fill(inside, 0.0).reshape(*batch, count)


def convex_areas_inside(
    rings: torch.Tensor, edge_starts: torch.Tensor, edge_ends: torch.Tensor
) -> torch.Tensor:
    """Return the area `(N,)` of each convex ring `(N, K, 2)` (counter-clockwise, closed implicitly: a box's corners, say) that lies inside polygons given by their edges `(E, 2)`, every ring of them with its interior on its left (exteriors counter-clockwise, holes clockwise: shapely's ``orient_polygons``).

    By Green's theorem over the overlap's boundary: the polygons' edges clipped to each
    ring, and each ring's edges where they lie inside the polygons (even-odd at the
    edge's start, then in or out at every polygon edge it crosses, by which way it
    crosses: no sorting).
    Each ring is measured from its first vertex, so map coordinates keep their precision.
    A ring edge along a polygon edge, a vertex on an edge and coinciding vertices are
    decided as for the ring moved by a vanishing step towards +x, then a smaller one
    towards +y: every such tie is broken the same way, so the area is the limit of that
    move, which is the area itself. Padding edges
    collapsed to a point add nothing. Rings are taken in chunks of at most an eighth of
    `MAX_POINT_SEGMENT_PAIRS` ring-edge and polygon-edge pairs (each pair holds about ten
    float64 temporaries) to bound memory.
    """
    if rings.shape[0] == 0:
        return rings.new_zeros(0)
    pairs = max(1, rings.shape[1] * edge_starts.shape[0])
    chunk = max(1, MAX_POINT_SEGMENT_PAIRS // 8 // pairs)
    return torch.cat(
        [_convex_areas_inside(part, edge_starts, edge_ends) for part in rings.split(chunk)]
    )


def _convex_areas_inside(
    rings: torch.Tensor, edge_starts: torch.Tensor, edge_ends: torch.Tensor
) -> torch.Tensor:
    """`convex_areas_inside` for one chunk of rings `(N, K, 2)`."""
    origin = rings[:, :1]
    corners = rings - origin  # (N, K, 2)
    starts, ends = edge_starts[None] - origin, edge_ends[None] - origin  # (N, E, 2)
    sides = corners.roll(-1, dims=1) - corners  # each ring edge, (N, K, 2)
    normals = torch.stack((-sides[..., 1], sides[..., 0]), dim=-1)  # pointing inside the ring

    # The polygons' edges clipped to each ring (Cyrus-Beck): the parameters [low, high] of
    # each edge on the inner side of every ring edge.
    steps = ends - starts
    lead = ((starts[:, :, None] - corners[:, None]) * normals[:, None]).sum(-1)  # (N, E, K)
    rate = (steps[:, :, None] * normals[:, None]).sum(-1)
    bound = -lead / torch.where(rate == 0, torch.ones_like(rate), rate)
    low = torch.where(rate > 0, bound, -torch.inf).amax(-1).clamp(min=0.0)
    high = torch.where(rate < 0, bound, torch.inf).amin(-1).clamp(max=1.0)
    # A point on a ring edge's line counts on its left (inside the ring) when the ring's
    # vanishing move takes the line to the point's right: the edge heads towards +y, or
    # along -x.
    left = (sides[..., 1] > 0) | ((sides[..., 1] == 0) & (sides[..., 0] < 0))  # (N, K)
    beyond = (lead < 0) | ((lead == 0) & ~left[:, None])
    kept = (low < high) & ~((rate == 0) & beyond).any(-1)
    first, last = starts + low[..., None] * steps, starts + high[..., None] * steps
    clipped = 0.5 * (first[..., 0] + last[..., 0]) * (last[..., 1] - first[..., 1])
    area = torch.where(kept, clipped, torch.zeros_like(clipped)).sum(-1)

    # Each ring edge where it lies inside the polygons. It starts inside or not (even-odd)
    # and enters or leaves at each polygon edge it crosses: one whose ends lie on either
    # side of its line while its own ends lie on either side of that edge's line. It enters
    # when it crosses from the edge's right to its left, the polygons' interior side. So the
    # part inside needs no sorting: the integral of x dy is the start's share over the whole
    # edge plus, per crossing, +-(the rest of the edge).
    sx, sy = sides[..., 0, None], sides[..., 1, None]  # (N, K, 1)
    qx, qy = corners[..., 0, None], corners[..., 1, None]
    tips = corners.roll(-1, dims=1)
    tx, ty = tips[..., 0, None], tips[..., 1, None]
    ax, ay = starts[:, None, :, 0], starts[:, None, :, 1]  # (N, 1, E)
    bx, by = ends[:, None, :, 0], ends[:, None, :, 1]
    ex, ey = steps[:, None, :, 0], steps[:, None, :, 1]
    offset = sx * qy - sy * qx  # the ring edge's line through its start
    before = sx * ay - sy * ax - offset  # which side of that line each polygon edge starts
    after = sx * by - sy * bx - offset  # and ends
    on_left = left[..., None]
    crosses = ((before > 0) | ((before == 0) & on_left)) != ((after > 0) | ((after == 0) & on_left))
    head = ex * (qy - ay) - ey * (qx - ax)  # which side of the polygon edge the ring edge starts
    tail = ex * (ty - ay) - ey * (tx - ax)  # and ends
    # A ring vertex on a polygon edge's line counts on its left when the move takes it there.
    moved_left = (ey < 0) | ((ey == 0) & (ex > 0))
    crosses &= ((head > 0) | ((head == 0) & moved_left)) != (
        (tail > 0) | ((tail == 0) & moved_left)
    )
    turn = sx * ey - sy * ex  # nonzero where it crosses
    at = (head / torch.where(crosses, turn, torch.ones_like(turn))).clamp(0.0, 1.0)
    entering = torch.where(turn < 0, 1.0, -1.0).to(at.dtype)  # its right to its left
    # The ray towards +x from the moved start meets an edge that passes its height (an end
    # at that height counts below) and has it strictly on the side the ray leaves from.
    meets = ((ay > qy) != (by > qy)) & torch.where(ey > 0, head > 0, head < 0)
    start_inside = meets.sum(-1) % 2 == 1  # (N, K)

    def primitive(s: torch.Tensor) -> torch.Tensor:
        """The integral of x dy from the ring edge's start to `s`, over dy."""
        return qx * s + 0.5 * sx * s * s

    whole = primitive(torch.ones_like(qx))[..., 0]  # (N, K)
    rest = torch.where(crosses, entering * (whole[..., None] - primitive(at)), 0.0).sum(-1)
    along = (torch.where(start_inside, whole, torch.zeros_like(whole)) + rest) * sides[..., 1]
    return area + along.sum(-1)


def union_outline(
    edge_starts: torch.Tensor, edge_ends: torch.Tensor, max_pairs: int = MAX_POINT_SEGMENT_PAIRS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the outline of the union of polygons given by their edges `(K, E, 2)` (padding edges collapsed to a point), as the starts and ends `(N, 2)` of the edge parts with the polygons on one side only.

    An edge two polygons run through in opposite directions is a seam between them and is
    dropped; one they run through in the same direction (duplicate polygons) is kept once.
    Every other edge is cut where it crosses or touches another polygon's edge, and a piece
    is kept when the polygons cover exactly one side of it, probed `OUTLINE_PROBE_M` off its
    middle (even-odd, `points_in_polygons`). So a seam between neighbours whose vertices
    differ, or a sliver narrower than the probe between them, is inside the union, and an
    edge inside the union within the probe's reach of its boundary is drawn too. Where
    edges of overlapping polygons lie along each other over only part of their length, on
    the same side, that part is returned once per polygon: the outline then repeats pieces,
    with no interior edge and no gap. No polygon gives no edge.
    Edge pairs are taken in chunks of at most an eighth of `max_pairs` (each pair holds a
    few float64 temporaries) and the probes go through `polygons_containing`, so memory is
    bounded whatever the number of edges.
    """
    polygons, width = edge_starts.shape[:2]
    owner = torch.arange(polygons, device=edge_starts.device)[:, None].expand(-1, width)
    starts, ends, owner = edge_starts.reshape(-1, 2), edge_ends.reshape(-1, 2), owner.reshape(-1)
    real = torch.linalg.vector_norm(ends - starts, dim=-1) > MIN_SEGMENT_M
    starts, ends, owner = starts[real], ends[real], owner[real]
    if not len(starts):
        return starts, ends

    def same(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(a[:, None] - b[None], dim=-1) <= MIN_SEGMENT_M

    def chunks(count: int) -> tuple[torch.Tensor, ...]:
        rows = torch.arange(count, device=starts.device)
        return rows.split(max(1, max_pairs // 8 // count))

    keep = []
    for part in chunks(len(starts)):
        other = owner[part, None] != owner[None]
        seam = same(starts[part], ends) & same(ends[part], starts) & other
        again = same(starts[part], starts) & same(ends[part], ends)
        keep.append(~seam.any(-1) & ~(again & (owner[part, None] > owner[None])).any(-1))
    kept = torch.cat(keep)
    starts, ends, owner = starts[kept], ends[kept], owner[kept]
    if not len(starts):
        return starts, ends
    piece_starts, piece_ends, piece_normals = [], [], []
    for part in chunks(len(starts)):
        # Cut each edge where another polygon's edge crosses it: the pieces between consecutive cuts.
        cuts = crossing_parameters(starts[part, None], ends[part, None], starts[None], ends[None])
        cuts = torch.where((owner[part, None] != owner[None]) & cuts.isfinite(), cuts, torch.inf)
        cuts = cuts.sort(-1).values[:, : int(cuts.isfinite().sum(-1).max())].clamp(max=1.0)
        edge = cuts.new_zeros(len(part), 1)
        low, high = torch.cat((edge, cuts), dim=-1), torch.cat((cuts, edge + 1.0), dim=-1)
        piece = high - low > 1e-9
        direction = ends[part] - starts[part]
        length = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1) / length
        piece_starts.append((starts[part, None] + low[..., None] * direction[:, None])[piece])
        piece_ends.append((starts[part, None] + high[..., None] * direction[:, None])[piece])
        piece_normals.append(normal[:, None].expand(-1, piece.shape[1], -1)[piece])
    first, last = torch.cat(piece_starts), torch.cat(piece_ends)
    middle, reach = (first + last) / 2, torch.cat(piece_normals) * OUTLINE_PROBE_M
    probes = torch.cat((middle + reach, middle - reach))
    point, _ = polygons_containing(
        probes, edge_starts, edge_ends, max_pairs=max(1, max_pairs // 8 // max(1, width))
    )
    covered = torch.zeros(len(probes), dtype=torch.bool, device=probes.device)
    covered[point] = True
    outer = covered[: len(middle)] != covered[len(middle) :]
    return first[outer], last[outer]
