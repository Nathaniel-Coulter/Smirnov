# shockfm_tokenizer.py

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Any, Optional
import pickle

import numpy as np


N_BINS_DEFAULT = 16
OUTLIER_LOWER_Q = 0.01
OUTLIER_UPPER_Q = 0.99


TOKEN_GROUPS: Dict[str, List[str]] = {
    "price_activity": [
        "ret_1",
        "ret_from_start",
        "abs_ret_1",
        "bar_range",
    ],
    "event_intensity": [
        "event_count",
        "volume_sum",
        "avg_size",
        "trade_event_count",
    ],
    "flow": [
        "buy_count",
        "sell_count",
        "side_imbalance",
    ],
    "book_activity": [
        "bid_event_count",
        "ask_event_count",
        "book_event_count",
    ],

    # Split top-of-book so vocab does not explode as badly
    "spread_microprice": [
        "spread",
        "mid",
        "microprice",
    ],
    "l1_depth": [
        "l1_bid_size",
        "l1_ask_size",
        "l1_obi",
    ],
}


BINS_BY_FEATURE: Dict[str, int] = {
    "ret_1": 8,
    "ret_from_start": 8,
    "abs_ret_1": 8,
    "bar_range": 8,

    "event_count": 8,
    "volume_sum": 8,
    "avg_size": 8,
    "trade_event_count": 8,

    "buy_count": 12,
    "sell_count": 12,
    "side_imbalance": 16,

    "bid_event_count": 12,
    "ask_event_count": 12,
    "book_event_count": 16,

    "spread": 8,
    "mid": 16,
    "microprice": 16,

    "l1_bid_size": 16,
    "l1_ask_size": 16,
    "l1_obi": 16,
}


LOG_FEATURES = {
    "event_count",
    "volume_sum",
    "avg_size",
    "buy_count",
    "sell_count",
    "bid_event_count",
    "ask_event_count",
    "book_event_count",
    "trade_event_count",
    "l1_bid_size",
    "l1_ask_size",
}


class ShockFMTokenizer:
    """
    TradeFM-style mixed-base tokenizer adapted to ES microstructure-state sequences.

    Input:
        X: np.ndarray [n_samples, seq_len, n_features]

    Output:
        dict[group_name] -> np.ndarray [n_samples, seq_len]

    Each group is encoded as one composite integer token.
    """

    def __init__(
        self,
        sequence_features: List[str],
        token_groups: Optional[Dict[str, List[str]]] = None,
        bins_by_feature: Optional[Dict[str, int]] = None,
        log_features: Optional[set[str]] = None,
        outlier_lower_q: float = OUTLIER_LOWER_Q,
        outlier_upper_q: float = OUTLIER_UPPER_Q,
    ) -> None:
        self.sequence_features = list(sequence_features)
        self.feature_to_idx = {f: i for i, f in enumerate(self.sequence_features)}

        self.token_groups = token_groups or TOKEN_GROUPS
        self.bins_by_feature = bins_by_feature or BINS_BY_FEATURE
        self.log_features = set(log_features or LOG_FEATURES)

        self.outlier_lower_q = float(outlier_lower_q)
        self.outlier_upper_q = float(outlier_upper_q)

        self.edges: Dict[str, np.ndarray] = {}
        self.clip_lo: Dict[str, float] = {}
        self.clip_hi: Dict[str, float] = {}

        self.group_bases: Dict[str, List[int]] = {}
        self.group_vocab_sizes: Dict[str, int] = {}

        self._calibrated = False

        self._validate_groups()

    def _validate_groups(self) -> None:
        missing = sorted(
            {f for fs in self.token_groups.values() for f in fs}
            - set(self.sequence_features)
        )
        if missing:
            raise ValueError(f"Token groups reference missing sequence features: {missing}")

    def calibrate(self, X_train: np.ndarray) -> None:
        if X_train.ndim != 3:
            raise ValueError(f"Expected X_train [n, seq, features], got {X_train.shape}")

        flat = X_train.reshape(-1, X_train.shape[-1])

        for feature in self.sequence_features:
            idx = self.feature_to_idx[feature]
            vals = flat[:, idx].astype(np.float64)
            vals = vals[np.isfinite(vals)]

            if vals.size == 0:
                vals = np.array([0.0], dtype=np.float64)

            if feature in self.log_features:
                vals = np.log1p(np.clip(vals, 0.0, None))
                lo = float(np.quantile(vals, 0.0))
                hi = float(np.quantile(vals, self.outlier_upper_q))
            else:
                lo = float(np.quantile(vals, self.outlier_lower_q))
                hi = float(np.quantile(vals, self.outlier_upper_q))

            if not np.isfinite(lo):
                lo = 0.0
            if not np.isfinite(hi):
                hi = lo + 1.0
            if hi <= lo:
                hi = lo + 1e-9

            clipped = np.clip(vals, lo, hi)
            n_bins = int(self.bins_by_feature.get(feature, N_BINS_DEFAULT))

            qs = np.linspace(0, 1, n_bins + 1)[1:-1]
            edges = np.quantile(clipped, qs).astype(np.float64)
            edges = np.unique(edges)

            if edges.size == 0:
                edges = np.array([hi], dtype=np.float64)

            self.edges[feature] = edges
            self.clip_lo[feature] = lo
            self.clip_hi[feature] = hi

        self.group_bases = {}
        self.group_vocab_sizes = {}

        for group_name, features in self.token_groups.items():
            bases = [int(self.bins_by_feature.get(f, N_BINS_DEFAULT)) for f in features]
            vocab = 1
            for b in bases:
                vocab *= b

            self.group_bases[group_name] = bases
            self.group_vocab_sizes[group_name] = int(vocab)

        self._calibrated = True

    def _bin_feature(self, feature: str, values: np.ndarray) -> np.ndarray:
        if not self._calibrated:
            raise RuntimeError("Tokenizer is not calibrated.")

        v = values.astype(np.float64)

        if feature in self.log_features:
            v = np.log1p(np.clip(v, 0.0, None))

        v = np.clip(v, self.clip_lo[feature], self.clip_hi[feature])
        idx = np.digitize(v, self.edges[feature]).astype(np.int64)

        n_bins = int(self.bins_by_feature.get(feature, N_BINS_DEFAULT))
        return np.clip(idx, 0, n_bins - 1)

    def encode_group(self, X: np.ndarray, group_name: str) -> np.ndarray:
        if group_name not in self.token_groups:
            raise KeyError(f"Unknown group: {group_name}")

        features = self.token_groups[group_name]
        bases = self.group_bases[group_name]

        token = np.zeros(X.shape[:2], dtype=np.int64)

        multiplier = 1
        for feature, base in reversed(list(zip(features, bases))):
            idx = self.feature_to_idx[feature]
            binned = self._bin_feature(feature, X[:, :, idx])
            token += binned * multiplier
            multiplier *= base

        return token.astype(np.int64)

    def encode_all(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        if X.ndim != 3:
            raise ValueError(f"Expected X [n, seq, features], got {X.shape}")

        return {
            group_name: self.encode_group(X, group_name)
            for group_name in self.token_groups
        }

    def decode_group_token(self, group_name: str, token: int) -> Dict[str, int]:
        if group_name not in self.token_groups:
            raise KeyError(f"Unknown group: {group_name}")

        features = self.token_groups[group_name]
        bases = self.group_bases[group_name]

        t = int(token)
        out = []

        for feature, base in reversed(list(zip(features, bases))):
            out.append((feature, t % base))
            t //= base

        return dict(reversed(out))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "ShockFMTokenizer":
        with open(path, "rb") as f:
            obj = pickle.load(f)

        if not isinstance(obj, cls):
            raise TypeError(f"Expected ShockFMTokenizer, got {type(obj)}")

        return obj

    def summary(self) -> Dict[str, Any]:
        return {
            "calibrated": self._calibrated,
            "sequence_features": self.sequence_features,
            "token_groups": self.token_groups,
            "bins_by_feature": self.bins_by_feature,
            "log_features": sorted(self.log_features),
            "group_bases": self.group_bases,
            "group_vocab_sizes": self.group_vocab_sizes,
            "outlier_lower_q": self.outlier_lower_q,
            "outlier_upper_q": self.outlier_upper_q,
        }