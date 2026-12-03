"""Export the Flask project's trained inference models and render a static demo."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from flask import render_template

from src import app as site


class InferenceModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.model
        self.post_processor = model.post_processor

    def forward(self, image):
        prediction = self.post_processor(self.model(image))
        return prediction.pred_score, prediction.anomaly_map


def export_category(category, target):
    import onnx
    import onnxruntime

    model, _ = site.get_model(category)
    inference = InferenceModel(model).eval()
    generator = torch.Generator().manual_seed(42)
    image = torch.rand((1, 3, *site.IMAGE_SIZE), generator=generator)
    with torch.no_grad():
        torch.onnx.export(
            inference,
            (image,),
            target,
            input_names=["image"],
            output_names=["score", "anomaly_map"],
            opset_version=18,
            dynamo=False,
        )
        expected = inference(image)

    onnx.checker.check_model(target)
    session = onnxruntime.InferenceSession(target, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": image.numpy()})
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference.numpy(), rtol=1e-4, atol=1e-5)
    print(f"Verified ONNX scores and anomaly maps for {category}.", flush=True)
    site.MODEL_CACHE.pop(category)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    models = output / "models"
    models.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    site.DEVICE = torch.device("cpu")
    for category in site.REGISTRY:
        export_category(category, models / f"{category}.onnx")

    with site.app.test_client() as client:
        categories = client.get("/categories").get_json()
        for category in categories["categories"]:
            category.pop("dataset_download_url", None)
    (output / "categories.json").write_text(json.dumps(categories), encoding="utf-8")

    with site.app.test_request_context():
        html = render_template("index.html", browser_demo=True)
    (output / "index.html").write_text(html, encoding="utf-8")

    source = Path(__file__).resolve().parent
    shutil.copy2(source / "inference.js", output / "inference.js")
    shutil.copytree(source / "examples", output / "examples", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
