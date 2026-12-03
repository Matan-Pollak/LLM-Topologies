"""
Mean of per-workload edge-load CDFs (used by pipeline/steps/s04d_fig08_one_link_hbi.py for Fig. 8).

For topology t and load x,
    F(x) = (1/55) * sum_w  #{links of workload w with load <= x} / #links of workload w
F is a right-continuous step function that changes only at the distinct positive loads of the workloads, so it
is stored exactly as its corner points. A log axis cannot show load 0, so each curve starts at the left edge of
the axis at F(0) = the mean share of idle links, holds that value up to the smallest positive load, then steps.
"""
import numpy as np


def mean_cdf(loads_per_workload):
    """Exact corners of F: (x_i, F(x_i)) at every distinct positive load, plus F(0) = mean idle share.
    Every per-workload array must be sorted (np.searchsorted)."""
    X = np.unique(np.concatenate([l[l > 0] for l in loads_per_workload]))
    F = 100.0 * np.mean([np.searchsorted(l, X, side="right") / len(l) for l in loads_per_workload], axis=0)
    F0 = 100.0 * np.mean([np.searchsorted(l, 0.0, side="right") / len(l) for l in loads_per_workload])
    return X, F, F0


def marker_indices(x, num_markers=30):
    """About 30 markers evenly spaced in log x, snapped to the nearest corner."""
    lx = np.log10(x)
    idx = []
    for target in np.linspace(lx.min(), lx.max(), num_markers):
        k = int(np.argmin(np.abs(lx - target)))
        if k not in idx:
            idx.append(k)
    return sorted(idx)
