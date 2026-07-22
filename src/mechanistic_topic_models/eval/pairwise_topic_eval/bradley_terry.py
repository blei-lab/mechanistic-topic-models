import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

AVERAGE_ELO_RATING = 1500


def _compute_elo(score: np.ndarray, base_rating: float = None) -> np.ndarray:
    """
    Convert a Bradley–Terry score to an Elo rating.

    Parameters
    ----------
    score : np.ndarray
        Bradley–Terry score array.
    base_rating : float
        Elo rating for the reference item. If None, we shift so that the
        average rating becomes AVERAGE_ELO_RATING.

    Returns
    -------
    np.ndarray
        Elo ratings.
    """
    K = 400.0 / math.log(10.0)
    if base_rating is None:
        elo = K * score
        return elo + AVERAGE_ELO_RATING - np.mean(elo)
    else:
        return K * score + base_rating


class BradleyTerry:
    """
    A class to fit the Bradley–Terry model for pairwise comparisons (winner-loser data).

    Public interface:
      - fit(...)
      - predict_probability(item_a, item_b)
      - predict_win_rate()
      - get_scores()
      - get_elo_ratings()
      - bootstrap_confidence_intervals(...)
    """

    def __init__(self, reference_item: int = 0, tolerance: float = 1e-8, max_iter: int = 200):
        """
        Parameters
        ----------
        reference_item : int
            Index of the item used as the reference (its parameter pinned to 0).
        tolerance : float
            Convergence threshold for logistic regression.
        max_iter : int
            Maximum number of iterations for logistic regression.
        """
        self.reference_item: int = reference_item
        self.tolerance: float = tolerance
        self.max_iter: int = max_iter

        # After a successful main fit:
        self.n_items: int = 0
        self.item_map: Dict[str, int] = {}
        self.reverse_item_map: Dict[int, str] = {}
        self.scores: np.ndarray = np.array([])

        # Keep the original data for bootstrap, plus column names
        self._data: pd.DataFrame = pd.DataFrame()
        self._winner_col: str = ""
        self._loser_col: str = ""

        # We'll store the discovered item list so we can re-use the same items
        # (and indexing) in bootstrap resamples.
        self._all_items: np.ndarray = np.array([])

    # -------------------------------------------------------------------------
    # Private helpers: data prep, design matrix building, logistic fitting
    # -------------------------------------------------------------------------

    def _prepare_data_main_fit(
        self, data: pd.DataFrame, winner_col: str, loser_col: str
    ) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str], np.ndarray]:
        """
        Discover items from 'data' and build the pairwise counts array.

        Returns
        -------
        counts : np.ndarray (n_items x n_items)
            Where counts[i,j] = number of times item i beat item j.
        item_map : Dict[str, int]
            Maps each item label to an integer index [0..n_items-1].
        reverse_item_map : Dict[int, str]
            Inverse of item_map.
        items : np.ndarray
            The array of unique item labels discovered.
        """
        # Identify items
        winners = data[winner_col].unique()
        losers = data[loser_col].unique()
        items = np.unique(np.concatenate([winners, losers]))
        n_items = len(items)

        # Build maps
        item_map = {item: idx for idx, item in enumerate(items)}
        reverse_item_map = {idx: item for item, idx in item_map.items()}

        # Build pairwise counts
        counts = np.zeros((n_items, n_items), dtype=float)
        for _, row in data.iterrows():
            i = item_map[row[winner_col]]
            j = item_map[row[loser_col]]
            counts[i, j] += 1.0

        return counts, item_map, reverse_item_map, items

    def _prepare_data_fixed_items(
        self, data: pd.DataFrame, all_items: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
        """
        Build pairwise counts from 'data', but do NOT discover items. We re-use 'all_items'
        to ensure consistent indexing. If some item doesn't appear in 'data', it just gets 0 counts.

        Returns
        -------
        counts : np.ndarray (n_items x n_items)
        item_map : Dict[str, int]
        reverse_item_map : Dict[int, str]
        """
        n_items = len(all_items)
        item_map = {item: idx for idx, item in enumerate(all_items)}
        reverse_item_map = {idx: item for item, idx in item_map.items()}

        counts = np.zeros((n_items, n_items), dtype=float)
        for _, row in data.iterrows():
            i = item_map[row[self._winner_col]]
            j = item_map[row[self._loser_col]]
            counts[i, j] += 1.0

        return counts, item_map, reverse_item_map

    def _build_design_matrix(
        self, counts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build logistic-regression design matrix (X, y, w) from pairwise counts.

        Returns
        -------
        X : (2 * P, n_items)
        y : (2 * P,)
        w : (2 * P,)
        """
        n_items = counts.shape[0]
        # Gather pairs (i,j) that actually appear
        pairs = []
        for i in range(n_items):
            for j in range(i + 1, n_items):
                n_ij = counts[i, j]
                n_ji = counts[j, i]
                if n_ij + n_ji > 0:
                    pairs.append((i, j, n_ij, n_ji))

        n_pairs = len(pairs)
        X = np.zeros((2 * n_pairs, n_items))
        y = np.zeros(2 * n_pairs)
        w = np.zeros(2 * n_pairs)

        row = 0
        for i, j, n_ij, n_ji in pairs:
            # i beats j
            X[row, i] = 1.0
            X[row, j] = -1.0
            y[row] = 1.0
            w[row] = n_ij
            row += 1

            # j beats i
            X[row, i] = 1.0
            X[row, j] = -1.0
            y[row] = 0.0
            w[row] = n_ji
            row += 1

        return X, y, w

    def _run_logistic_regression(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """
        Fit logistic regression with no intercept and no penalty, returning the coefs.
        Reference item is pinned to 0 by subtracting its coefficient.

        Returns
        -------
        scores : np.ndarray of shape (n_items,)
        """
        lr = LogisticRegression(
            fit_intercept=False,
            penalty=None,
            tol=self.tolerance,
            max_iter=self.max_iter,
            solver="lbfgs",
        )
        lr.fit(X, y, sample_weight=w)
        coefs = lr.coef_[0]  # shape (n_items,)
        coefs -= coefs[self.reference_item]
        return coefs

    # -------------------------------------------------------------------------
    # Public methods
    # -------------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        winner_col: str = "winner",
        loser_col: str = "loser",
    ) -> None:
        """
        Main fit method using logistic regression. Discovers items from data,
        builds the design matrix, and solves for Bradley-Terry scores.

        Parameters
        ----------
        data : pd.DataFrame
            Must contain columns winner_col, loser_col
        winner_col : str
        loser_col : str
        """
        self._data = data.copy()
        self._winner_col = winner_col
        self._loser_col = loser_col

        # Discover items & build counts
        counts, item_map, rev_map, items = self._prepare_data_main_fit(
            data, winner_col, loser_col
        )

        # Build design matrix
        X, y, w = self._build_design_matrix(counts)
        # Fit logistic regression
        self.scores = self._run_logistic_regression(X, y, w)

        # Store item metadata
        self.n_items = len(items)
        self.item_map = item_map
        self.reverse_item_map = rev_map
        self._all_items = items

    def predict_probability(self, item_a: str, item_b: str) -> float:
        """
        Probability that item_a beats item_b under the fitted model:
            p(a beats b) = exp(score_a) / (exp(score_a) + exp(score_b))
        """
        i = self.item_map[item_a]
        j = self.item_map[item_b]
        ea = math.exp(self.scores[i])
        eb = math.exp(self.scores[j])
        return ea / (ea + eb)

    def predict_win_rate(self) -> Dict[str, float]:
        """
        Return each item's average probability of beating all the other items.
        """
        e = np.exp(self.scores)
        rates = {}
        for i in range(self.n_items):
            # p(i beats j) = e[i] / (e[i] + e[j])
            probs = e[i] / (e[i] + e)
            probs[i] = 0.0
            rates[self.reverse_item_map[i]] = probs.mean() * (
                self.n_items / (self.n_items - 1)
            )
        return rates

    def get_scores(self) -> Dict[str, float]:
        """
        Return the fitted Bradley-Terry scores as {item_label -> score}.
        The reference_item is pinned to score=0.
        """
        return {self.reverse_item_map[i]: self.scores[i] for i in range(self.n_items)}

    def get_elo_ratings(self, base_rating: float = None) -> Dict[str, float]:
        """
        Convert the Bradley-Terry scores to Elo ratings. The reference item is
        assigned base_rating if not None; otherwise we shift them so the
        average Elo is 1500.
        """
        elos = _compute_elo(self.scores, base_rating)
        return {self.reverse_item_map[i]: elos[i] for i in range(self.n_items)}

    def bootstrap_confidence_intervals(
        self,
        B: int = 200,
        alpha: float = 0.05,
        return_elo: bool = False,
        seed: int = 42,
    ) -> Dict[str, Tuple[float, float]]:
        """
        Estimate bootstrap confidence intervals for each item's Bradley–Terry score
        (or Elo rating).

        Parameters
        ----------
        B : int
            Number of bootstrap resamples.
        alpha : float
            Significance level (e.g., 0.05 => 95% CI).
        return_elo : bool
            If True, return Elo rating intervals rather than raw scores.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Tuple[float, float]]
            Maps item_label -> (lower_bound, upper_bound).
        """
        if self._data.empty:
            raise ValueError("No data found. Must call .fit(...) before bootstrap.")

        np.random.seed(seed)
        n_matches = len(self._data)

        # We'll collect B sets of fitted values, each shape = (n_items,)
        bootstrap_vals = np.zeros((B, self.n_items))

        for b in range(B):
            # Sample with replacement from main data
            indices = np.random.randint(0, n_matches, size=n_matches)
            sample_df = self._data.iloc[indices]

            # Build counts with the fixed item set
            counts_b, _, _ = self._prepare_data_fixed_items(sample_df, self._all_items)

            # Build design matrix & solve
            Xb, yb, wb = self._build_design_matrix(counts_b)
            scores_b = self._run_logistic_regression(Xb, yb, wb)

            if return_elo:
                scores_b = _compute_elo(scores_b)

            assert scores_b.shape == (self.n_items,)
            bootstrap_vals[b, :] = scores_b

        # Compute empirical percentiles
        lower_p = 100.0 * alpha / 2
        upper_p = 100.0 * (1 - alpha / 2)

        intervals = {}
        for i in range(self.n_items):
            item_label = self.reverse_item_map[i]
            # If these are raw Bradley-Terry scores, reference_item is pinned to 0.
            # We can keep it pinned in the main fit, but each bootstrap might slightly shift.
            # We'll just replicate your approach: if raw, set (0,0) for reference item.
            if not return_elo and i == self.reference_item:
                intervals[item_label] = (0.0, 0.0)
            else:
                vals = bootstrap_vals[:, i]
                lower_ci = np.percentile(vals, lower_p)
                upper_ci = np.percentile(vals, upper_p)
                intervals[item_label] = (lower_ci, upper_ci)

        return intervals

    def bootstrap_diff(
        self,
        item_a: str,
        item_b: str,
        B: int = 200,
        return_elo: bool = False,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Compute the bootstrap distribution of score_A - score_B over B resamples.

        Parameters
        ----------
        item_a : str
            Label of the first item (A).
        item_b : str
            Label of the second item (B).
        B : int
            Number of bootstrap resamples.
        return_elo : bool
            If True, return Elo ratings instead of raw scores.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        diffs : np.ndarray, shape (B,)
            score_A^(b) - score_B^(b) for each bootstrap replicate b.
        """
        if self._data.empty:
            raise ValueError("No data found. Must call .fit(...) before bootstrapping.")

        np.random.seed(seed)
        n_matches = len(self._data)
        n_items = self.n_items

        # Pre‐allocate matrix of shape (B, n_items)
        bootstrap_vals = np.zeros((B, n_items))

        for b in range(B):
            # 1) sample matches with replacement
            idxs = np.random.randint(0, n_matches, size=n_matches)
            df_b = self._data.iloc[idxs]

            # 2) re‐compute counts, design matrix, and fit
            counts_b, _, _ = self._prepare_data_fixed_items(df_b, self._all_items)
            Xb, yb, wb = self._build_design_matrix(counts_b)
            scores_b = self._run_logistic_regression(Xb, yb, wb)

            # 3) convert to Elo if needed
            if return_elo:
                scores_b = _compute_elo(scores_b)

            bootstrap_vals[b, :] = scores_b

        # look up their indices
        ia = self.item_map[item_a]
        ib = self.item_map[item_b]

        # difference distribution
        diffs = bootstrap_vals[:, ia] - bootstrap_vals[:, ib]
        return diffs

    def diff_ci(
        self,
        item_a: str,
        item_b: str,
        B: int = 200,
        alpha: float = 0.05,
        return_elo: bool = False,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """
        Compute a (1-alpha) CI for score_A - score_B using the bootstrap distribution.
        """
        diffs = self.bootstrap_diff(item_a, item_b, B=B, return_elo=return_elo, seed=seed)
        lower = np.percentile(diffs, 100 * (alpha / 2))
        upper = np.percentile(diffs, 100 * (1 - alpha / 2))
        return lower, upper

    def compare_to_reference(
        self,
        reference_item: str,
        B: int = 200,
        alpha: float = 0.05,
        return_elo: bool = False,
        seed: int = 42,
    ) -> Dict[str, Tuple[float, float, bool]]:
        """
        For a given reference item, bootstrap the score difference between it
        and every other item, returning each (lower_ci, upper_ci, significant).

        Parameters
        ----------
        reference_item : str
            The item to compare everyone else against.
        B : int
            Number of bootstrap resamples.
        alpha : float
            Significance level (e.g. 0.05 => 95% CI).
        return_elo : bool
            If True, return Elo rating intervals rather than raw scores.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        Dict[item, (lower_ci, upper_ci, significant)]
        """
        if self._data.empty:
            raise ValueError("Must call .fit(...) before comparing.")

        # Ensure the reference exists
        if reference_item not in self.item_map:
            raise ValueError(f"Unknown item label: {reference_item!r}")

        results: Dict[str, Tuple[float, float, bool]] = {}
        for other_item in self.item_map.keys():
            if other_item == reference_item:
                continue

            # Bootstrap CI on the difference reference - other
            lower, upper = self.diff_ci(
                item_a=reference_item,
                item_b=other_item,
                B=B,
                alpha=alpha,
                return_elo=return_elo,
                seed=seed,
            )
            # Significant if CI excludes zero
            significant = not (lower <= 0 <= upper)
            results[other_item] = (lower, upper, significant)

        return results
