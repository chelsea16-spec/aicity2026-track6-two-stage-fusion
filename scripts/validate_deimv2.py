from pathlib import Path
from typing import Annotated, Optional

import torch
from cyclopts import App, Parameter
from hafnia import utils as hafnia_utils
from hafnia.dataset.benchmark.benchmark import metric_calculations, run_inference_on_dataset
from hafnia.dataset.dataset_names import SampleField, SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.primitives import Bbox
from hafnia.experiment import HafniaLogger
from hafnia.experiment.command_builder import auto_save_command_builder_schema
from hafnia.log import user_logger

from train_deimv2 import DEIMv2WrappedModel, get_dataset_task_from_model_primitive
from trainer_object_detection import utils

app = App(name="validate_deimv2", help="Run DEIMv2 inference on Hafnia validation split only")


@app.default
def main(
    project_name: Annotated[str, Parameter(help="Project name")] = "DEIMv2 Validation",
    config_path: Annotated[str, Parameter(help="DEIMv2 config matching the checkpoint")] = (
        "third_party/DEIMv2/configs/deimv2/aicity_deimv2_dinov3_l.yml"
    ),
    checkpoint_path: Annotated[str, Parameter(help="Trained DEIMv2 .pth checkpoint")] = (
        "pretrained_models/best_stg1.pth"
    ),
    threshold: Annotated[float, Parameter(help="Prediction confidence threshold")] = 0.05,
    task_name: Annotated[Optional[str], Parameter(help="Dataset task name")] = None,
    samples: Annotated[Optional[int], Parameter(help="Optional validation sample count")] = None,
):
    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    logger = HafniaLogger(project_name=project_name)

    if hafnia_utils.is_hafnia_cloud_job():
        dataset = HafniaDataset.from_path(hafnia_utils.get_dataset_path_in_hafnia_cloud())
    else:
        dataset = HafniaDataset.from_name("eccv-cross-city", version="1.0.0")

    task_info = get_dataset_task_from_model_primitive(dataset, Bbox, task_name)
    dataset_val = dataset.create_split_dataset(split_name=SplitName.VAL)
    if samples is not None:
        dataset_val = dataset_val.select_samples(n_samples=samples)

    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint.resolve()}")

    logger.log_configuration({
        "mode": "validation_only",
        "model": "DEIMv2",
        "config_path": config_path,
        "checkpoint_path": checkpoint_path,
        "threshold": threshold,
        "samples": samples,
        "split": "VAL",
        "device": device,
    })

    model = DEIMv2WrappedModel(
        config_path=config_path,
        checkpoint_path=checkpoint,
        task=task_info,
        threshold=threshold,
        device=device,
    )
    model.optimize_for_inference()

    user_logger.info(f"[DEIMv2 VAL] Running on {len(dataset_val.samples)} validation images")
    prediction_dataset = run_inference_on_dataset(dataset=dataset_val, model=model)

    metrics = metric_calculations(prediction_dataset=prediction_dataset)
    for metric_name, metric_value in metrics.items():
        logger.log_metric(metric_name, metric_value, step=0)

    output_dir = logger._path_artifacts()
    drop_columns = [SampleField.FILE_PATH, SampleField.VIDEO_INFO, SampleField.CAMERA_INFO, SampleField.META]
    prediction_dataset.samples = prediction_dataset.samples.drop(drop_columns, strict=False)
    prediction_dataset.write_annotations(output_dir)

    user_logger.info(f"[DEIMv2 VAL] Output written to: {output_dir}")
    return logger


if __name__ == "__main__":
    schema_path = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL, order=2)
    user_logger.info(f"Launch schema saved to: {schema_path}")
    app()
