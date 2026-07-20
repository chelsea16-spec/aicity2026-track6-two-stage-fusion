from pathlib import Path
from typing import Annotated, Optional, Type, Union, List
import subprocess
import sys

import polars as pl
import torch
from cyclopts import App, Parameter
from hafnia import utils as hafnia_utils
from hafnia.dataset.dataset_names import SampleField, SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.hafnia_dataset_types import TaskInfo
from hafnia.dataset.primitives import Bbox, Primitive
from hafnia.experiment import HafniaLogger
from hafnia.experiment.command_builder import auto_save_command_builder_schema
from hafnia.log import user_logger
from hafnia.dataset.benchmark.benchmark import metric_calculations, run_inference_on_dataset

from trainer_object_detection import utils

import shutil
import numpy as np
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from hafnia.dataset.benchmark.inference_model import ImageType, InferenceModel
from hafnia.dataset.hafnia_dataset_types import ModelInfo

app = App(name="train_deimv2", help="DEIMv2 Training on Hafnia")

class DEIMv2WrappedModel(InferenceModel):
    def __init__(
        self,
        config_path: Union[str, Path],
        checkpoint_path: Union[str, Path],
        task: TaskInfo,
        threshold: float = 0.05,
        device: str = "cuda",
    ):
        self.config_path = Path(config_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.task = task
        self.threshold = threshold
        self.device = device if torch.cuda.is_available() else "cpu"

        deimv2_root = Path("third_party/DEIMv2").resolve()
        if str(deimv2_root) not in sys.path:
            sys.path.append(str(deimv2_root))

        from engine.core import YAMLConfig

        cfg = YAMLConfig(str(self.config_path.resolve()), resume=str(self.checkpoint_path.resolve()))

        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        if "ema" in checkpoint:
            state = checkpoint["ema"]["module"]
        else:
            state = checkpoint["model"]

        cfg.model.load_state_dict(state)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = cfg.model.deploy()
                self.postprocessor = cfg.postprocessor.deploy()

            def forward(self, images, orig_target_sizes):
                outputs = self.model(images)
                outputs = self.postprocessor(outputs, orig_target_sizes)
                return outputs

        self.model = Model().to(self.device)
        self.model.eval()

        self.img_size = tuple(cfg.yaml_cfg["eval_spatial_size"])
        self.vit_backbone = any(
            key in cfg.yaml_cfg
            for key in ["DINOv3STAs", "DINOv3", "ViT", "VisionTransformer"]
        )

        transform_ops = [
            T.Resize(self.img_size),
            T.ToTensor(),
        ]

        if self.vit_backbone:
            transform_ops.append(
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            )

        self.transforms = T.Compose(transform_ops)

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(name="DEIMv2", tasks=[self.task])

    def optimize_for_inference(self):
        return None

    def predict(self, images: ImageType, sample_dict: Optional[dict] = None) -> List[Primitive]:
        if isinstance(images, Image.Image):
            im_pil = images.convert("RGB")
        elif isinstance(images, np.ndarray):
            im_pil = Image.fromarray(images).convert("RGB")
        else:
            im_pil = Image.fromarray(np.asarray(images)).convert("RGB")

        w, h = im_pil.size
        orig_size = torch.tensor([[w, h]], device=self.device)

        im_data = self.transforms(im_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(im_data, orig_size)

        labels, boxes, scores = self._parse_output(output)
        return self._to_bbox_primitives(labels, boxes, scores, image_shape=(h, w))

    def _parse_output(self, output):
        if isinstance(output, tuple) and len(output) == 3:
            labels, boxes, scores = output
            labels = labels[0]
            boxes = boxes[0]
            scores = scores[0]
            return labels, boxes, scores

        if isinstance(output, list) and len(output) > 0 and isinstance(output[0], dict):
            return output[0]["labels"], output[0]["boxes"], output[0]["scores"]

        if isinstance(output, dict):
            return output["labels"], output["boxes"], output["scores"]

        raise ValueError(f"Unsupported DEIMv2 output format: {type(output)}")

    def _to_bbox_primitives(self, labels, boxes, scores, image_shape) -> list[Bbox]:
        h, w = image_shape
        predictions_bboxes = []

        keep = scores > self.threshold
        labels = labels[keep].detach().cpu()
        boxes = boxes[keep].detach().cpu()
        scores = scores[keep].detach().cpu()

        for bbox, label, confidence in zip(boxes, labels, scores, strict=True):
            raw_class_idx = int(label.item())

            # DEIMv2 custom dataset 通常是 0-based。
            # 若遇到 1-based label，這裡做保護。
            if raw_class_idx >= len(self.task.classes) and 0 <= raw_class_idx - 1 < len(self.task.classes):
                class_idx = raw_class_idx - 1
            else:
                class_idx = raw_class_idx

            if class_idx < 0 or class_idx >= len(self.task.classes):
                continue

            x1, y1, x2, y2 = bbox.tolist()

            x1 = max(0.0, min(float(x1), float(w)))
            y1 = max(0.0, min(float(y1), float(h)))
            x2 = max(0.0, min(float(x2), float(w)))
            y2 = max(0.0, min(float(y2), float(h)))

            box_w = max(0.0, x2 - x1)
            box_h = max(0.0, y2 - y1)

            if box_w <= 0 or box_h <= 0:
                continue

            predictions_bboxes.append(
                Bbox(
                    height=box_h / h,
                    width=box_w / w,
                    top_left_x=x1 / w,
                    top_left_y=y1 / h,
                    class_idx=class_idx,
                    class_name=self.task.classes[class_idx].name,
                    confidence=float(confidence.item()),
                    ground_truth=False,
                )
            )

        return predictions_bboxes


@app.default
def main(
    project_name: Annotated[str, Parameter(help="Project name for the experiment")] = "Trainer DEIMv2",
    config_path: Annotated[
        str,
        Parameter(help="DEIMv2 config path"),
    ] = "third_party/DEIMv2/configs/deimv2/aicity_deimv2_hgnetv2_n_smoke.yml",
    pretrained_model: Annotated[
        str,
        Parameter(help="DEIMv2 pretrained checkpoint path"),
    ] = "pretrained_models/deimv2_hgnetv2_n_coco.pth",
    samples: Annotated[
        Optional[int],
        Parameter(help="Number of samples to use for smoke testing"),
    ] = None,
    epochs: Annotated[int, Parameter(help="Number of epochs")] = 1,
    learning_rate: Annotated[float, Parameter(help="DEIMv2 base learning rate")] = 0.0001,
    backbone_learning_rate: Annotated[float, Parameter(help="DEIMv2 backbone learning rate")] = 0.0004,
    resolution: Annotated[int, Parameter(help="Image resolution")] = 640,
    batch_size: Annotated[int, Parameter(help="Batch size")] = 1,
    task_name: Annotated[
        Optional[str],
        Parameter(help="Dataset task name if multiple bbox tasks exist"),
    ] = None,
    stop_early: Annotated[
        bool,
        Parameter(help="Stop after COCO conversion, before DEIMv2 training"),
    ] = False,
):
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        print("CUDA is available. Training on GPU.")
    else:
        print("CUDA is not available. Training on CPU.")

    logger = HafniaLogger(project_name=project_name)

    if hafnia_utils.is_hafnia_cloud_job():
        path_dataset = hafnia_utils.get_dataset_path_in_hafnia_cloud()
        dataset = HafniaDataset.from_path(path_dataset)
    else:
        dataset = HafniaDataset.from_name("eccv-cross-city", version="1.0.0")

    if samples is not None:
        dataset = dataset.select_samples(n_samples=samples)

    model_primitive = Bbox
    task_info = get_dataset_task_from_model_primitive(dataset, model_primitive, task_name)

    dataset_train_val = dataset.create_split_dataset(split_name=[SplitName.TRAIN, SplitName.VAL])
    dataset_train_val = remove_images_with_no_bboxes(dataset_train_val, model_primitive=model_primitive)
    dataset_test = dataset.create_split_dataset(split_name=SplitName.TEST)

    dataset_name = dataset_train_val.info.dataset_name
    dataset_path = Path(".data") / f"format_coco_roboflow_{dataset_name}"
    dataset_train_val.to_coco_format(dataset_path, task_name=task_info.name)

    user_logger.info(f"[DEIMv2] COCO dataset_path = {dataset_path.resolve()}")
    user_logger.info(f"[DEIMv2] train img_folder = {(dataset_path / 'train').resolve()}")
    user_logger.info(f"[DEIMv2] train ann_file = {(dataset_path / 'train' / '_annotations.coco.json').resolve()}")
    user_logger.info(f"[DEIMv2] valid img_folder = {(dataset_path / 'valid').resolve()}")
    user_logger.info(f"[DEIMv2] valid ann_file = {(dataset_path / 'valid' / '_annotations.coco.json').resolve()}")

    path_experiment = logger._local_experiment_path
    path_experiment.mkdir(parents=True, exist_ok=True)

    configuration = {
        "model": Path(config_path).stem,
        "pretrained_model": pretrained_model,
        "config_path": config_path,
        "dataset": dataset.info.dataset_name,
        "samples": samples,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "backbone_learning_rate": backbone_learning_rate,
        "resolution": resolution,
        "batch_size": batch_size,
        "has_cuda": has_cuda,
        "output_dir": path_experiment.as_posix(),
    }

    if has_cuda:
        configuration["device"] = "cuda"
        configuration["num_gpus"] = torch.cuda.device_count()
        configuration["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]

    logger.log_configuration(configuration)

    if stop_early:
        user_logger.info("[DEIMv2] Stop early after COCO conversion.")
        return logger

    deimv2_root = Path("third_party/DEIMv2").resolve()
    deimv2_train = deimv2_root / "train.py"

    cmd = [
        sys.executable,
        str(deimv2_train),
        "-c",
        str(Path(config_path).resolve()),
        "--seed",
        "0",
        "--use-amp",
        "--output-dir",
        str(path_experiment.resolve()),
        #path_experiment.as_posix(),
    ]

    pretrained_path = Path(pretrained_model)
    if pretrained_path.exists():
        cmd.extend(["-t", str(pretrained_path.resolve())])
    else:
        user_logger.warning(f"[DEIMv2] Pretrained model not found: {pretrained_model}. Training without -t.")

    user_logger.info(f"[DEIMv2] Running command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=deimv2_root.as_posix(), check=True)

    user_logger.info("[DEIMv2] Training finished. Preparing TEST inference...")

    # 找 DEIMv2 訓練輸出的 checkpoint
    all_pth = sorted(path_experiment.rglob("*.pth"))
    user_logger.info(f"[DEIMv2] Found checkpoints: {[p.name for p in all_pth]}")

    preferred_names = [
        "best_stg1.pth",
        "best.pth",
        "checkpoint_best.pth",
        "checkpoint_best_ema.pth",
        "checkpoint0000.pth",
        "000.pth",
        "latest.pth",
        "last.pth",
        "checkpoint.pth",
    ]

    checkpoint_path = None
    for name in preferred_names:
        matched = [p for p in all_pth if p.name == name]
        if matched:
            checkpoint_path = matched[0]
            break

    if checkpoint_path is None:
        if len(all_pth) == 0:
            raise FileNotFoundError(
                f"[DEIMv2] No .pth checkpoint found under {path_experiment}. "
                "DEIMv2 training finished but did not save a checkpoint."
            )
        checkpoint_path = all_pth[-1]

    user_logger.info(f"[DEIMv2] Using checkpoint for TEST inference: {checkpoint_path}")

    # 把 checkpoint 複製到 Hafnia checkpoints / model folder，避免 UI 顯示沒有 checkpoint
    checkpoints_folder_path = logger.path_model_checkpoints()
    checkpoints_folder_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_path, checkpoints_folder_path / checkpoint_path.name)

    model_folder_path = logger.path_model()
    model_folder_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_path, model_folder_path / checkpoint_path.name)

    # TEST split inference
    inference_model = DEIMv2WrappedModel(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        task=task_info,
        threshold=0.05,
        device="cuda" if has_cuda else "cpu",
    )

    inference_model.optimize_for_inference()

    dataset_with_predictions = run_inference_on_dataset(
        dataset=dataset_test,
        model=inference_model,
    )

    # 寫出 prediction annotations，平台才有東西可以上傳/評分
    path_experiment_output_folder = logger._path_artifacts()
    drop_columns = [SampleField.FILE_PATH, SampleField.VIDEO_INFO, SampleField.CAMERA_INFO, SampleField.META]
    dataset_with_predictions.samples = dataset_with_predictions.samples.drop(drop_columns, strict=False)
    dataset_with_predictions.write_annotations(path_experiment_output_folder)

    no_gt_data = dataset_test.samples.select(pl.col(task_info.primitive.column_name()).list.len()).sum().item() == 0
    if no_gt_data:
        user_logger.warning("No ground-truth annotations found in the test set. Skipping metric calculation.")
        return logger

    metrics = metric_calculations(prediction_dataset=dataset_with_predictions)
    for metric_name, metric_value in metrics.items():
        logger.log_metric(metric_name, metric_value, step=0)

    return logger


def remove_images_with_no_bboxes(dataset: HafniaDataset, model_primitive: Type[Primitive]) -> HafniaDataset:
    if not dataset.has_primitive(model_primitive):
        raise ValueError("Dataset does not contain bounding box information.")

    filter_column_name = model_primitive.column_name()
    samples_with_bboxes = dataset.samples.filter(pl.col(filter_column_name).list.len() > 0)
    dataset = dataset.update_samples(samples_with_bboxes)
    return dataset


def get_dataset_task_from_model_primitive(
    dataset: HafniaDataset,
    model_primitive: Type[Primitive],
    task_name: Optional[str] = None,
) -> TaskInfo:
    matching_tasks = dataset.info.get_tasks_by_primitive(model_primitive)

    if len(matching_tasks) == 1:
        return matching_tasks[0]

    if len(matching_tasks) == 0:
        available_primitives = [str(t.primitive.__name__) for t in dataset.info.tasks]
        raise ValueError(
            f"The selected model requires the dataset to have '{model_primitive}' annotations. "
            f"However, the dataset only contains: {available_primitives}"
        )

    if task_name is None:
        matching_task_names = [t.name for t in matching_tasks]
        raise ValueError(
            f"The dataset contains multiple tasks with primitive '{model_primitive}'. "
            f"Please specify --task-name. Matching tasks: {matching_task_names}"
        )

    model_task_info = dataset.info.get_task_by_name(task_name)

    if model_task_info.primitive != model_primitive:
        raise ValueError(f"The specified task '{task_name}' does not have the required primitive '{model_primitive}'.")

    return model_task_info


if __name__ == "__main__":
    path_launch_schema = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL, order=1)
    user_logger.info(f"Launch schema saved to: {path_launch_schema}")
    app()