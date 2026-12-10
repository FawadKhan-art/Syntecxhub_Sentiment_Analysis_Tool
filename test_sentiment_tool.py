import os
import unittest

from sentiment_tool import (build_pipeline, clean_text, compare_models, evaluate,
                            load_dataset, predict_text, split_data, tokenize)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reviews.csv")


class TestPreprocessing(unittest.TestCase):
    def test_clean_removes_noise(self):
        out = clean_text("LOVED it!!! http://x.com @bob <b>great</b> 123")
        self.assertNotIn("http", out)
        self.assertNotIn("@", out)
        self.assertNotIn("<", out)
        self.assertNotIn("1", out)

    def test_tokenize_stopwords_removed(self):
        self.assertEqual(tokenize("The movie was great"), ["movie", "great"])

    def test_negation_marking(self):
        self.assertIn("NOT_good", tokenize("This is not good"))
        self.assertIn("NOT_good", tokenize("it isn't good"))

    def test_negation_stops_at_punctuation(self):
        self.assertIn("great", tokenize("Not bad. Great film"))


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset(DATA)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_data(cls.df)

    def test_dataset_loaded(self):
        self.assertEqual(set(self.df["label"]), {"positive", "negative"})
        self.assertGreater(len(self.df), 100)

    def test_all_models_beat_chance(self):
        for _, acc, f1 in compare_models(self.df):
            self.assertGreater(acc, 0.8)
            self.assertGreater(f1, 0.8)

    def test_predictions(self):
        pipe = build_pipeline("tfidf", "lr").fit(self.X_train, self.y_train)
        self.assertEqual(predict_text(pipe, "I absolutely loved it, fantastic!")[0], "positive")
        self.assertEqual(predict_text(pipe, "Terrible, a total waste of money")[0], "negative")

    def test_negation_flips_meaning(self):
        pipe = build_pipeline("tfidf", "lr").fit(self.X_train, self.y_train)
        self.assertEqual(predict_text(pipe, "The food was not good at all")[0], "negative")

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset("nope.csv")


if __name__ == "__main__":
    unittest.main()
