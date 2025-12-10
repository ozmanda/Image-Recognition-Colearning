import unittest
from src.datasets.cardd import load_data
from typing import Dict
from torch import Tensor

class CarDD_Dataloader_test(unittest.TestCase):
    # def setUp(self):
    #     pass

    def test_coco_dataloader(self):
        # Placeholder for actual test implementation
        imgs, annotations = load_data(type='train', style='coco')
        self.assertIsInstance(imgs, Dict[int, Tensor])
        self.assertIsInstance(annotations, Dict)