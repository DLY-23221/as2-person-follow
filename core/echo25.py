"""Forward near-field only. Keep raw candidates for inspecting real low objects."""

import numpy as np
from path6 import MID

ORDINARY_MM = 150


def screen(p, gap, floor, drops, weak, occupied, grouped):
    # p includes the extra ring around the affected cells. Never infer new floor.
    if weak is None or not len(p):
        return {}
    x, y, _, _, _, _, h0, h, a, b, flags = p.T
    ordinary = h >= ORDINARY_MM
    rgb = (flags & 4) != 0
    # Hint bit comes from the pre-deskew model and already excludes high density,
    # vertical edges and objects. Re-check both independent empty references.
    lip = (
        (a >= 7)
        & (a <= 8)
        & (abs(b) <= 2)
        & (x >= 360)
        & (x <= 395)
        & (abs(y) <= 125)
        & (h0 >= 55)
        & (h0 <= 75)
        & (h >= 75)
        & (h <= 90)
        & (abs(h - h0) <= 15)
        & (gap <= 1 / 3)
        & ((flags & 13) == 9)
    )
    # A low return on a coherent structure stays in the original 3-D detector.
    # Isolated low returns cannot vote for a high return in the same XY column.
    if ordinary.all():
        return {}
    links = grouped(p[:, 3:6])
    structure = links.getnnz(axis=1) > 0 if hasattr(links, "getnnz") else links.any(axis=1)
    out = {}
    for i, j in np.unique(p[(flags & 16) != 0, 8:10], axis=0).tolist():
        if not (7 <= i <= 19 and abs(j) <= 5 and occupied[MID + i, MID + j]):
            continue
        area = (abs(a - i) <= 1) & (abs(b - j) <= 1)
        if not 3 <= area.sum() <= 40 or (rgb & area).any() or ordinary[area].all():
            continue
        row, col = MID + i, MID + j
        local = np.s_[row - 1 : row + 2, col - 1 : col + 2]
        if drops[local].any() or weak[row, col] or weak[local].sum() > 1:
            continue
        observed = int(floor[local].sum())
        visible = floor[row + 1 : row + 3, col - 1 : col + 2]
        # Normal 4/9 support or two fully observed strips just ahead of the blind lip.
        lip_ok = i == 7 and observed >= 2 and visible.all(axis=0).sum() >= 2
        # The front edge of the body is next to a blind row. Re-evaluate
        # the original low reference only, using the adjacent observed patch.
        # Count actual floor, not inferred floor. Keep every non-lip point.
        if i == 7 and observed >= 2 and lip[area & (a == i) & (b == j)].all() and not weak[local].any():
            ahead = np.s_[row : row + 3, col - 1 : col + 2]
            own = (a == i) & (b == j)
            close_low = area & (h <= 165)
            neighbour_ref = (
                (gap <= 1 / 3)
                & ((flags & 13) == 9)
                & (h0 <= 75)
                & (h0 >= 55)
                & (h >= 75)
                & (h <= 90)
                & (abs(h - h0) <= 15)
            )
            if (
                own.any()
                and floor[ahead].sum() >= 4
                and visible.any(axis=1).all()
                and not (drops[ahead] | weak[ahead]).any()
                and neighbour_ref[close_low].all()
                and not (area & structure & (h > 165)).any()
            ):
                out[i, j] = "DIRECT_LIP30"
                continue
        noise = ~ordinary & ~structure & ~rgb & (h >= 75) & (observed >= 4)
        if lip_ok and not (area & ~lip & (h <= 165)).any():
            noise |= lip
        if not (noise & area).any():
            continue
        own = (a == i) & (b == j)
        left = area & ~noise
        if (left & own).any():
            # Never suppress a coherent, persistent-capable obstacle or unverified low object.
            if left.sum() >= 3 or (left & (structure | ~ordinary)).any():
                continue
            # An unmatched high point is only isolated if there is no support on
            # another side of its cell. Restrict this exception to dual references.
            if not lip_ok or not (area & noise & lip).any() or left.sum() != 1:
                continue
        out[i, j] = "LIP_REFERENCE25" if (lip & area & noise).any() else "SCATTER_BELOW_150MM"
    return out
