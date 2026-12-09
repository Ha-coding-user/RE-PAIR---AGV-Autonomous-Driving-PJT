import argparse
from pathlib import Path

import torch
import torch.nn as nn

from models.lraspp import build_lraspp


class ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="outputs/lraspp_mobilenetv3_baseline/best.pth"
    )
    parser.add_argument(
        "--output",
        default="outputs/lraspp_floor.onnx"
    )
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    state = checkpoint.get("model", checkpoint)

    model = build_lraspp(
        num_classes=2,
        pretrained_backbone=False
    )

    model.load_state_dict(state)
    model.eval()

    wrapper = ExportWrapper(model)
    wrapper.eval()

    dummy = torch.randn(
        1, 3, 240, 320,
        dtype=torch.float32
    )

    Path(args.output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=None,
        dynamo=False,
        external_data=False,
    )

    print("ONNX exported:", args.output)


if __name__ == "__main__":
    main()