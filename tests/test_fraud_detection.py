import unittest

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from src.fraud_detection import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    engineer_features,
    make_preprocessor,
    prepare_features,
    predict_knn_from_scratch,
    predict_transaction,
    score_transactions,
)
from src.run_experiments import select_feature_sets


class FraudDetectionTests(unittest.TestCase):
    def sample_transactions(self):
        return pd.DataFrame(
            {
                "TransactionId": ["tx-1", "tx-2", "tx-3"],
                "BatchId": ["b-1", "b-2", "b-3"],
                "AccountId": ["a-1", "a-2", "a-3"],
                "SubscriptionId": ["s-1", "s-2", "s-3"],
                "CustomerId": ["c-1", "c-2", "c-3"],
                "CurrencyCode": ["UGX"] * 3,
                "CountryCode": [256] * 3,
                "ProviderId": ["ProviderId_1", "ProviderId_2", "ProviderId_1"],
                "ProductId": ["ProductId_1", "ProductId_2", "ProductId_1"],
                "ProductCategory": ["airtime", "utility_bill", "airtime"],
                "ChannelId": ["ChannelId_1", "ChannelId_2", "ChannelId_1"],
                "Amount": [100.0, -250.0, 500.0],
                "Value": [100.0, 250.0, 500.0],
                "TransactionStartTime": [
                    "2018-11-15T02:18:49Z",
                    "2018-11-16T13:20:00Z",
                    "2018-11-17T23:59:59Z",
                ],
                "PricingStrategy": [2, 1, 2],
                TARGET_COLUMN: [0, 1, 0],
            }
        )

    def test_prepare_features_removes_identifiers_and_extracts_time_features(self):
        features, target = prepare_features(self.sample_transactions())

        self.assertEqual(target.tolist(), [0, 1, 0])
        self.assertEqual(set(features.columns), set(FEATURE_COLUMNS))
        self.assertFalse({"TransactionId", "AccountId", TARGET_COLUMN}.intersection(features.columns))
        self.assertEqual(features["Hour"].tolist(), [2, 13, 23])
        self.assertEqual(features["DayOfWeek"].tolist(), [3, 4, 5])
        self.assertEqual(features["IsWeekend"].tolist(), [0, 0, 1])

    def test_prepare_features_rejects_invalid_timestamps(self):
        frame = self.sample_transactions()
        frame.loc[0, "TransactionStartTime"] = "not-a-date"

        with self.assertRaisesRegex(ValueError, "invalid TransactionStartTime"):
            prepare_features(frame)

    def test_preprocessor_accepts_feature_subset_without_leaking_dropped_columns(self):
        X = engineer_features(self.sample_transactions())
        processor = make_preprocessor(features=("Amount", "ProviderId"), dense=True)

        transformed = processor.fit_transform(X)

        self.assertEqual(transformed.shape, (3, 3))
        self.assertEqual(processor.feature_names_in_.tolist(), X.columns.tolist())

    def test_pricing_strategy_is_treated_as_a_category_not_a_continuous_scale(self):
        X = engineer_features(self.sample_transactions())
        processor = make_preprocessor(features=("PricingStrategy",), dense=True)

        transformed = processor.fit_transform(X)

        self.assertEqual(transformed.shape, (3, 2))
        self.assertTrue(np.array_equal(transformed[0], transformed[2]))
        self.assertFalse(np.array_equal(transformed[0], transformed[1]))

    def test_preprocessor_imputes_missing_and_ignores_unseen_categories(self):
        X = engineer_features(self.sample_transactions())
        X.loc[0, "Amount"] = np.nan
        X.loc[0, "ProviderId"] = np.nan
        X.loc[2, "ProviderId"] = "ProviderId_new"
        processor = make_preprocessor(dense=True)

        transformed = processor.fit(X.iloc[:2]).transform(X.iloc[2:])

        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(transformed.shape[0], 1)

    def test_final_feature_set_keeps_all_inputs_and_subset_only_selects_top_eight(self):
        importance = {feature: float(index) for index, feature in enumerate(reversed(FEATURE_COLUMNS))}

        selected, final_features = select_feature_sets(importance)

        self.assertEqual(len(selected), 8)
        self.assertEqual(selected, list(reversed(FEATURE_COLUMNS))[:8])
        self.assertEqual(final_features, list(FEATURE_COLUMNS))

    def test_batch_scoring_handles_unseen_rows_and_keeps_target_out_of_inputs(self):
        class FixedScores:
            def predict_proba(self, frame):
                self.columns = frame.columns.tolist()
                return np.array([[0.2, 0.8], [0.8, 0.2], [0.4, 0.6]])

        model = FixedScores()
        raw = self.sample_transactions()
        raw.loc[2, "ProviderId"] = "new-provider"

        result = score_transactions(
            model,
            raw,
            features=("Amount", "ProviderId"),
            threshold=0.5,
        )

        self.assertEqual(result["decision"].tolist(), ["Review", "Not flagged", "Review"])
        self.assertEqual(result["risk_score"].tolist(), [0.8, 0.2, 0.6])
        self.assertEqual(model.columns, ["Amount", "ProviderId"])
        self.assertEqual(len(result), len(raw))

    def test_predict_transaction_returns_decision_and_uncalibrated_score(self):
        class FixedScoreModel:
            def predict_proba(self, frame):
                self.received_columns = frame.columns.tolist()
                return np.array([[0.7, 0.3]])

        model = FixedScoreModel()
        prediction, score = predict_transaction(
            model,
            self.sample_transactions().iloc[[0]],
            features=("Amount", "ProviderId"),
            threshold=0.25,
        )

        self.assertEqual(prediction, 1)
        self.assertAlmostEqual(score, 0.3)
        self.assertEqual(model.received_columns, ["Amount", "ProviderId"])

    def test_scratch_knn_matches_sklearn_on_toy_data(self):
        x_train = np.array([[0.0], [1.0], [4.0], [5.0]])
        y_train = np.array([0, 0, 1, 1])
        x_test = np.array([[0.2], [4.8], [2.5]])

        actual = predict_knn_from_scratch(x_train, y_train, x_test, k=3)
        reference = KNeighborsClassifier(n_neighbors=3).fit(x_train, y_train)

        self.assertTrue(np.array_equal(actual, reference.predict(x_test)))

    def test_scratch_knn_rejects_invalid_k(self):
        with self.assertRaisesRegex(ValueError, "k must be between 1 and the training size"):
            predict_knn_from_scratch([[0.0]], [0], [[1.0]], k=2)


if __name__ == "__main__":
    unittest.main()
