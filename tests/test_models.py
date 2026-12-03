import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from video_pose_dataset.models import MODEL_NAMES, model_factory


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_model_factory(model_name):
    num_classes = 18
    model = model_factory(model_name, num_classes, pretrained=False)
    img = torch.rand((1, 3, 224, 224))
    trajectory = model(img)

    assert trajectory.shape == (1, num_classes)
    del model
    del img
    del trajectory
