import unittest

import torch

from scene_census.dataset import harbor, training_tensors
from scene_census.loss import losses
from scene_census.network import CensusNet
from scene_census.novelty import best_unknown_box, novelty_counts


class OpenSetTests(unittest.TestCase):
    def test_count_misses_wrong_labels_and_false_unknowns(self):
        def entry(category, left):
            return {"category": category, "score": .8, "box": [left, 0, left + 5, 5]}

        truth = {"segments": [entry(8, 0), entry(8, 10), entry(8, 20), entry(2, 30)]}
        prediction = {"segments": [entry(8, 0), entry(1, 10), entry(8, 30), entry(8, 40)]}
        self.assertEqual(novelty_counts([{"truth": truth, "prediction": prediction}]),
                         {"targets": 3, "matched_as_unknown": 1, "matched_as_known": 1, "missed": 1,
                          "unknown_on_known_objects": 1, "unmatched_unknown_predictions": 1})
        self.assertEqual(best_unknown_box(truth, prediction), 1.)

    def test_exposure_never_changes_a_test_image(self):
        base = harbor(4, "test", panorama=True)
        extra = harbor(4, "test", panorama=True, exposure=True)
        self.assertEqual(base.image.tobytes(), extra.image.tobytes())
        self.assertEqual(base.annotation, extra.annotation)
        image, semantic, entries = training_tensors(harbor(3, "train", exposure=True), 128)
        self.assertIn(-1, [entry[0] for entry in entries])
        torch.set_num_threads(2)
        for detector in ("dense", "query"):
            network = CensusNet(detector)
            value = losses(network(torch.from_numpy(image[None])), torch.from_numpy(semantic[None]), [entries])
            value["total"].backward()
            self.assertTrue(torch.isfinite(value["total"]))
