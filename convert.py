import mmcv
import torch
from mmcv.runner import load_checkpoint
from mmseg.models import build_segmentor


class Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        self.img_metas = [
            [
                {
                    "ori_shape": [0, 0],
                    "img_shape": [0, 0],
                    "pad_shape": [0, 0],
                    "additional_channel": "",
                    "flip": False,
                }
            ]
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [3, H, W], uint8
        x = x.float()
        mean = torch.Tensor([123.675, 116.28, 103.53]).to(x).reshape(-1, 1, 1)
        std = torch.Tensor([58.395, 57.12, 57.375]).to(x).reshape(-1, 1, 1)
        x = (x - mean) / std
        x = x.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]
        mask = self.model(img=x, img_metas=self.img_metas, return_loss=False, rescale=False)[0]
        H, W = mask.shape
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask)
        return mask.to(torch.uint8), torch.tensor(
            [
                torch.sum(mask == 0) / (H * W),
                torch.sum(mask == 1) / (H * W),
                torch.sum(mask == 2) / (H * W),
            ], 
            dtype=torch.float32,
        )


config = "./work_dirs/seg_twohands_ccda/seg_twohands_ccda.py"
checkpoint = "./work_dirs/seg_twohands_ccda/best_mIoU_iter_56000.pth"

if isinstance(config, str):
    config = mmcv.Config.fromfile(config)
elif not isinstance(config, mmcv.Config):
    raise TypeError("config must be a filename or Config object, " "but got {}".format(type(config)))
config.model.pretrained = None
config.model.train_cfg = None
model = build_segmentor(config.model, test_cfg=config.get("test_cfg"))
if checkpoint is not None:
    checkpoint = load_checkpoint(model, checkpoint, map_location="cpu")
    model.CLASSES = checkpoint["meta"]["CLASSES"]
    model.PALETTE = checkpoint["meta"]["PALETTE"]
model.cfg = config  # save the config in the model for convenience

device = "cuda" if torch.cuda.is_available() else "cpu"

wrapper = Wrapper(model)
wrapper.to(device)
wrapper.eval()
image = torch.randint(0, 256, (3, 360, 480)).to(torch.uint8).to(device)

with torch.no_grad():
    mask, freq = wrapper(image)
    print(mask.shape, freq)

    torch.onnx.export(
        wrapper,
        image,
        "model.onnx",
        input_names=["image"],
        output_names=["mask", "freq"],
        # dynamic_axes={"image": {0: "batch_size"}, "mask": {0: "batch_size"}},
        # opset_version=16,
    )
