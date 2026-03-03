import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import DBAxialFormerV2


def test_db_axialformer_v2_batch_forward_shape():
    model = DBAxialFormerV2(
        num_classes=6,
        in_channels=2,
        stem_channels=80,
        dims=(80, 160, 320, 640),
        depths=(2, 2, 6, 2),
        heads=(2, 4, 8, 16),
        use_band_selection=True,
        use_stem_antialias=True,
    )
    model.eval()
    x = torch.randn(2, 2, 129, 33)
    y = model(x)
    assert y.shape == (2, 6)


def test_db_axialformer_v2_single_sample_forward_shape():
    model = DBAxialFormerV2(
        num_classes=6,
        in_channels=2,
        stem_channels=80,
        dims=(80, 160, 320, 640),
        depths=(2, 2, 6, 2),
        heads=(2, 4, 8, 16),
        use_band_selection=True,
        use_stem_antialias=False,
    )
    model.eval()
    x = torch.randn(2, 129, 33).unsqueeze(0)
    y = model(x)
    assert y.shape == (1, 6)
