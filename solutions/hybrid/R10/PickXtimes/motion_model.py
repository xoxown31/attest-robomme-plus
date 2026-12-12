"""Fitted motion model of the moving target: p(t) = c + a cos(w t) + b sin(w t) (harmonic ellipse),
fitted at run time from the target positions the controller observed in this episode (grid over w + linear LSQ).
Falls back to constant velocity / static when the harmonic fit is poor."""
import numpy as np

W_GRID = np.linspace(2 * np.pi / 400, 2 * np.pi / 40, 400)  # rad/step: periods 40..400 steps


def fit_harmonic(ts, ps, w_grid=W_GRID):
    ts = np.asarray(ts, float); ps = np.asarray(ps, float)
    if len(ts) < 12 or np.ptp(ts) < 15:
        return None
    best = None
    t0 = ts[-1]
    for w in w_grid:
        A = np.stack([np.ones_like(ts), np.cos(w * (ts - t0)), np.sin(w * (ts - t0))], 1)
        coef, res, *_ = np.linalg.lstsq(A, ps, rcond=None)
        r = np.sqrt(np.mean(np.sum((A @ coef - ps) ** 2, 1)))
        if best is None or r < best[0]:
            best = (r, w, coef)
    # refine w with finer grid around best
    w0 = best[1]; dw = (w_grid[1] - w_grid[0])
    for w in np.linspace(w0 - dw, w0 + dw, 41):
        A = np.stack([np.ones_like(ts), np.cos(w * (ts - t0)), np.sin(w * (ts - t0))], 1)
        coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
        r = np.sqrt(np.mean(np.sum((A @ coef - ps) ** 2, 1)))
        if r < best[0]:
            best = (r, w, coef)
    r, w, coef = best
    return {"rms": float(r), "w": float(w), "coef": coef, "t0": float(t0)}


def predict(model, t):
    w, coef, t0 = model["w"], model["coef"], model["t0"]
    t = np.atleast_1d(np.asarray(t, float))
    A = np.stack([np.ones_like(t), np.cos(w * (t - t0)), np.sin(w * (t - t0))], 1)
    return A @ coef


def fit_phase(model, ts, ps, n_grid=240):
    """Keep shape (c, a, b) and w of `model`; re-estimate only the time offset from recent observations."""
    ts = np.asarray(ts, float); ps = np.asarray(ps, float)
    if len(ts) < 3:
        return None
    per = 2 * np.pi / model["w"]
    best = None
    for d in np.linspace(0, per, n_grid, endpoint=False):
        m = dict(model); m["t0"] = model["t0"] + d
        r = np.sqrt(np.mean(np.sum((predict(m, ts) - ps) ** 2, 1)))
        if best is None or r < best[0]:
            best = (r, m)
    r, m = best
    m = dict(m); m["rms"] = float(r)
    return m
