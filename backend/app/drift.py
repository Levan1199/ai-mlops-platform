import numpy as np
from scipy.stats import ks_2samp

def calculate_psi(reference, current, bins = 10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    # Bins from the baseline values.
    inner_edges = np.quantile(
        reference,
        np.linspace(0, 1, bins + 1)[1:-1],
    )

    edges = np.unique(
        np.concatenate(([-np.inf], inner_edges, [np.inf]))
    )

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    smoothing = 1e-6
    reference_pct = (reference_counts + smoothing) / (
        len(reference) + smoothing * len(reference_counts)
    )

    current_pct = (current_counts + smoothing) / (
        len(current) + smoothing * len(current_counts)
    )

    return float(
        np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))
    )

def calculate_ks(reference, current):
    result = ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)