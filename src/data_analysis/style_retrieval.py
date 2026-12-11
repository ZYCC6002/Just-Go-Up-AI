"""Interpretable distances between routes in a grade and angle cohort."""

from collections.abc import Sequence

import numpy as np

from data_analysis.style_analysis import (
    FEAT_CRIMP_FRAC,
    FEAT_FOOT_FRAC,
    FEAT_JUG_FRAC,
    FEAT_KNN_MOVE_DIST,
    FEAT_NUM_HOLDS,
    FEAT_PINCH_FRAC,
    FEAT_SLOPER_FRAC,
    FEAT_STEP_X_VAR,
    extract_features,
)
from data_preprocessing.route_preprocessing import RouteSample

FEATURE_GROUPS = {
    "grip_mix": (FEAT_JUG_FRAC, FEAT_SLOPER_FRAC, FEAT_CRIMP_FRAC, FEAT_PINCH_FRAC),
    "hand_spacing": (FEAT_KNN_MOVE_DIST, FEAT_STEP_X_VAR),
    "foot_fraction": (FEAT_FOOT_FRAC,),
    "hold_count": (FEAT_NUM_HOLDS,),
}


def layout_key(sample: RouteSample) -> tuple[int, tuple[tuple[int, int], ...]]:
    """Identify identical hold and role assignments regardless of token order."""
    holds = zip(
        sample.tokens["hole_encoded_id"].tolist(),
        sample.tokens["role_encoded_id"].tolist(),
        strict=True,
    )
    return sample.layout_id, tuple(sorted(holds))


class StyleRetriever:
    def __init__(self, samples: Sequence[RouteSample], *, hold_count_weight: float = 0.25):
        self.layouts = [layout_key(sample) for sample in samples]
        first_indices = {}
        for index, layout in enumerate(self.layouts):
            first_indices.setdefault(layout, index)
        self.unique_indices = list(first_indices.values())
        features = extract_features(samples).astype(np.float64)
        scales = features[self.unique_indices].std(axis=0)
        self.features = features / np.where(scales > 1e-8, scales, 1.0)
        self.weights = np.array([1.0, 1.0, 1.0, hold_count_weight])
        self.weights /= self.weights.sum()

    def neighbors(self, query: int, k: int) -> list[tuple[int, float, np.ndarray]]:
        differences = np.abs(self.features - self.features[query])
        contributions = np.column_stack([
            differences[:, columns].mean(axis=1) for columns in FEATURE_GROUPS.values()
        ]) * self.weights
        distances = contributions.sum(axis=1)
        seen = {self.layouts[query]}
        results = []
        for index in np.argsort(distances, kind="stable"):
            layout = self.layouts[index]
            if layout in seen:
                continue
            seen.add(layout)
            results.append((int(index), float(distances[index]), contributions[index]))
            if len(results) == k:
                break
        return results
