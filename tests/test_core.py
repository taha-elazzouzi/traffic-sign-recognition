import io
import pytest
import torch
from PIL import Image
from src.data.preprocessing import InvalidImageError, load_image, preprocess
from src.models.model_factory import create_model, load_checkpoint, model_kwargs, save_checkpoint
from src.inference.predictor import Predictor
from src.utils.config import load_config

CFG = load_config(classes=list(range(10)))


def test_preprocess_shape():
    x = preprocess(Image.new("RGBA", (30, 50)), 64, [0.5] * 3, [0.5] * 3)
    assert x.shape == (3, 64, 64)


def test_invalid_image():
    with pytest.raises(InvalidImageError):
        load_image(io.BytesIO(b"not an image"))


@pytest.mark.parametrize("name", ["cnn", "mobilenet_v3"])
def test_forward_checkpoint_and_prediction(name, tmp_path):
    kwargs = model_kwargs(CFG, name)
    if name == "mobilenet_v3":
        kwargs["pretrained"] = False
    model = create_model(name, 10, kwargs).eval()
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 10)
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, name, kwargs, CFG)
    loaded, ckpt = load_checkpoint(path)
    assert ckpt["class_names"] == [CFG["data"]["class_names"][i] for i in range(10)]
    torch.testing.assert_close(loaded(x), model(x))
    result = Predictor(path).predict(Image.new("RGB", (40, 40)))
    assert len(result.top) == 3
    assert sum(result.probabilities.values()) == pytest.approx(100, abs=0.01)
