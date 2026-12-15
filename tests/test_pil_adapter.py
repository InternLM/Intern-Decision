"""CPU-only regression checks for the single-request PIL fallback."""

import unittest
from unittest.mock import Mock

import torch

from src.inference.hf_backend import _PilImageProcessorAdapter


class PilAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Mock(image_token="<|image_pad|>")
        self.tokenizer.convert_tokens_to_ids.return_value = 42
        self.tokenizer.return_value = {"input_ids": torch.tensor([[0, 42]])}
        self.images = Mock(merge_size=2)
        self.adapter = _PilImageProcessorAdapter(self.images, self.tokenizer)

    def test_each_original_placeholder_uses_its_own_grid(self):
        for sides in ((2,), (2, 3), (3, 2), (2, 2), (2, 3, 4)):
            with self.subTest(sides=sides):
                grids = torch.tensor([[1, 2 * side, 2 * side] for side in sides])
                self.images.return_value = {"image_grid_thw": grids}
                token = self.tokenizer.image_token
                text = "before " + " between ".join([token] * len(sides)) + " after"
                self.adapter([text], images=[object() for _ in sides])
                expanded = " between ".join(token * (side**2) for side in sides)
                self.assertEqual(self.tokenizer.call_args.args[0], f"before {expanded} after")

    def test_rejects_extra_or_missing_placeholders(self):
        self.images.return_value = {"image_grid_thw": torch.tensor([[1, 4, 4]])}
        for text in ("none", "<|image_pad|> and <|image_pad|>"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "placeholders"):
                self.adapter([text], images=[object()])
        self.tokenizer.assert_not_called()
