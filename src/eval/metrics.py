import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd

class RegressionMetrics():
    def __init__(self, y_true):
        self.y_true = y_true

    def predict(self, y_pred):
        """
        Compute RMSE and MAE between true and predicted ratings.

        Parameters:
        y_pred: array-like of shape (n_samples,)
            Estimated target values.

        Returns:
        tuple of RMSE and MAE
        """
        rmse = np.sqrt(mean_squared_error(self.y_true, y_pred))
        mae = mean_absolute_error(self.y_true, y_pred)
        return rmse, mae
    
class TopKMetrics():
    def __init__(self, train, test, K_list: list[int] = [5, 10, 20], relevance_threshold: int = 4.0):
        self.train = train
        self.test = test
        self.relevance_threshold = relevance_threshold

        self.catalog_items = self._make_catalog_items()
        self.gt = self._make_ground_truth()
        self.seen = self._get_user_seen_items()
        self.K_list = K_list

    def _make_catalog_items(self):
        """
        Build set of all movieIds in the catalog.
        """
        return set(self.train['movieId'].unique())

    def _make_ground_truth(self):
        """
        Build ground-truth dict: userId -> set of relevant (positive) movieIds from test.
        Only items with rating >= threshold are considered positives.
        """
        pos = self.test.loc[self.test['rating'] >= self.relevance_threshold, ['userId', 'movieId']]
        gt = pos.groupby('userId')['movieId'].apply(set).to_dict()
        return gt

    def _get_user_seen_items(self):
        """
        Build dict of user -> set(items) they've interacted with in TRAIN (to avoid recommending seen items).
        """
        seen = self.train.groupby('userId')['movieId'].apply(set).to_dict()
        return seen
        
    def precision_at_k(self, recommended, relevant, k):
        """
        recommended: list of itemIds ranked by score (top-K already or longer list)
        relevant: set of itemIds (ground truth positives for the user)
        """
        if k == 0:
            return 0.0
        rec_k = recommended[:k]
        hits = sum(1 for i in rec_k if i in relevant)
        return hits / k

    def recall_at_k(self, recommended, relevant, k):
        if not relevant:
            return np.nan  # will exclude users with no positives from averaging
        rec_k = recommended[:k]
        hits = sum(1 for i in rec_k if i in relevant)
        return hits / len(relevant)

    def dcg_at_k(self, recommended, relevant, k):
        """
        Binary relevance DCG. If you later want graded relevance, replace 1 with a gain function.
        """
        rec_k = recommended[:k]
        dcg = 0.0
        for rank, item in enumerate(rec_k, start=1):
            rel = 1.0 if item in relevant else 0.0
            dcg += rel / np.log2(rank + 1)
        return dcg

    def ndcg_at_k(self, recommended, relevant, k):
        if not relevant:
            return np.nan
        ideal_hits = min(len(relevant), k)
        # IDCG: best case is all top-k are relevant
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
        if idcg == 0:
            return np.nan
        return self.dcg_at_k(recommended, relevant, k) / idcg

    def hitrate_at_k(self, recommended, relevant, k):
        if not relevant:
            return np.nan
        rec_k = recommended[:k]
        return 1.0 if any(i in relevant for i in rec_k) else 0.0

    def coverage_at_k(self, recs_df, all_items, K=10):
        """
        Fraction of catalog that appears at least once in the top-K across all users.
        recs_df: columns ['userId','movieId','score']
        all_items: iterable or set of all itemIds (e.g., catalog in TRAIN)
        """
        recs_df = recs_df.sort_values(['userId','score','movieId'], ascending=[True, False, True])
        topk = recs_df.groupby('userId').head(K)
        recommended_unique = set(topk['movieId'].unique())
        return len(recommended_unique) / len(all_items)
    
    def predict(self, recs_pop):
        """
        Compute metrics for top-K recommendations.
        """
        # Sort recommendations by userId, score, and movieId
        self.recs_df = recs_pop[['userId','movieId','score']].copy()
        self.recs_df = self.recs_df.sort_values(['userId','score','movieId'], ascending=[True, False, True])

        # Group by userId and get the top K recommendations
        self.user2recs = self.recs_df.groupby('userId')['movieId'].apply(list).to_dict()
    
        # Compute metrics for each K
        rows = []
        for K in self.K_list:
            precisions, recalls, ndcgs, hitrates = [], [], [], []
            for user, rec_list in self.user2recs.items():
                relevant = self.gt.get(user, set())
                p = self.precision_at_k(rec_list, relevant, K)
                r = self.recall_at_k(rec_list, relevant, K)
                n = self.ndcg_at_k(rec_list, relevant, K)
                h = self.hitrate_at_k(rec_list, relevant, K)

                # we exclude NaN users (no relevant items) from P/R/NDCG means
                if not np.isnan(p): precisions.append(p)
                if not np.isnan(r): recalls.append(r)
                if not np.isnan(n): ndcgs.append(n)
                if not np.isnan(h): hitrates.append(h)

            rows.append({
                'K': K,
                'Precision@K': np.mean(precisions) if precisions else np.nan,
                'Recall@K':    np.mean(recalls)    if recalls    else np.nan,
                'NDCG@K':      np.mean(ndcgs)      if ndcgs      else np.nan,
                'HitRate@K':   np.mean(hitrates)   if hitrates   else np.nan,
                'Coverage@K':  self.coverage_at_k(self.recs_df, self.catalog_items, K) 
            })

        self.rank_report = pd.DataFrame(rows).set_index('K')
        return self.rank_report
