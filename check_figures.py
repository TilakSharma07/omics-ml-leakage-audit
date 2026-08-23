"""Render both figures and report text-box collisions.

Not part of the package: a development check. Overlap is computed on visible
text boxes only, and a tick label sitting on its own spine is not a finding.
"""

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import leakage_audit.figures as LF  # noqa: E402


def _significant(a, b, min_frac: float = 0.05) -> bool:
    """True when two boxes overlap enough to be a visual defect.

    Bare ``Bbox.overlaps`` counts a shared edge as an overlap, and text is
    routinely placed flush against a neighbour on purpose, so require the
    intersection to cover a fraction of the smaller box. The fraction is small
    deliberately: it is there to absorb hairline adjacency, not to excuse real
    collisions.
    """
    if not a.overlaps(b):
        return False
    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
    if dx <= 0 or dy <= 0:
        return False
    smaller = min(a.width * a.height, b.width * b.height)
    return smaller > 0 and (dx * dy) / smaller >= min_frac


def collisions(fig):
    # Run the layout before reading any box. savefig(bbox_inches="tight") lays
    # out against its own renderer, so a figure that has only been saved still
    # carries pre-layout geometry on the canvas: axis labels report at their
    # unpositioned coordinates, which lands them on top of their own tick
    # labels. Every "collision" between an axis label and its ticks is that
    # artefact, not a defect in the figure.
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    spines = [
        (s, s.get_window_extent(r))
        for ax in fig.axes
        for s in ax.spines.values()
        if s.get_visible()
    ]
    ticks = {
        ax: set(
            ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both")
        )
        for ax in fig.axes
    }
    found = [
        (a.get_text()[:30], b.get_text()[:30])
        for i, (a, ba) in enumerate(texts)
        for b, bb in texts[i + 1 :]
        if _significant(ba, bb)
    ]
    found += [
        (t.get_text()[:30], f"spine:{s.spine_type}")
        for t, bt in texts
        for s, bs in spines
        if _significant(bt, bs) and t not in ticks[s.axes]
    ]
    return found


def main() -> int:
    # Build through the package, not a copy of its wiring. This script used to
    # assemble the figures itself, drifted out of step with the audit (it kept
    # rendering a stale two-task layout), and then overwrote the real figures
    # with its own -- so the check was validating something nobody shipped.
    captured = LF.build_all("results", "figures")
    real_close = plt.close

    bad = 0
    for name, fig in zip(("fig1_protocols", "fig2_diagnostics"), captured, strict=True):
        found = collisions(fig)
        bad += len(found)
        print(f"{name}: {len(found)} collision(s)")
        for a, b in found:
            print(f"    {a!r} <-> {b!r}")
        real_close(fig)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
