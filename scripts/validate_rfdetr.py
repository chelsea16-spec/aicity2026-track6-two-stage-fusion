from pathlib import Path
from typing import Annotated, Optional, Type

import torch
from cyclopts import App, Parameter
from hafnia import utils as hafnia_utils
from hafnia.dataset.benchmark.benchmark import metric_calculations, run_inference_on_dataset
from hafnia.dataset.dataset_names import SampleField, SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.hafnia_dataset_types import TaskInfo
from hafnia.dataset.primitives import Primitive
from hafnia.experiment import HafniaLogger
from hafnia.experiment.command_builder import auto_save_command_builder_schema
from hafnia.log import user_logger

from trainer_object_detection import utils
from trainer_object_detection.wrapped_model import InferenceConfig, InitModelConfig, WrappedModel

app = App(name="validate_rfdetr", help="Run RF-DETR inference on Hafnia validation split only")


@app.default
def main(
    project_name: Annotated[str, Parameter(help="Project name")] = "RF-DETR Validation",
    model_path: Annotated[str, Parameter(help="Trained RF-DETR Hafnia .zip model")] = (
        "pretrained_models/checkpoint_best_total.zip"
    ),
    task_name: Annotated[Optional[str], Parameter(help="Dataset task name")] = None,
    samples: Annotated[Optional[int], Parameter(help="Optional validation sample count")] = None,
    inference_config: Annotated[Optional[InferenceConfig], Parameter(help="Inference configuration")] = None,
):
    inference_config = inference_config or InferenceConfig()
    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    logger = HafniaLogger(project_name=project_name)

    if hafnia_utils.is_hafnia_cloud_job():
        dataset = HafniaDataset.from_path(hafnia_utils.get_dataset_path_in_hafnia_cloud())
    else:
        dataset = HafniaDataset.from_name("eccv-cross-city", version="1.0.0")

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"RF-DETR model not found: {model_file.resolve()}")

    model_config = InitModelConfig.load_model(model_file.as_posix(), use_weights=True)
    task_info = get_dataset_task_from_model_primitive(
        dataset=dataset,
        model_primitive=model_config.task.primitive,
        task_name=task_name,
    )

    dataset_val = dataset.create_split_dataset(split_name=SplitName.VAL)
    if samples is not None:
        dataset_val = dataset_val.select_samples(n_samples=samples)

    logger.log_configuration({
        "mode": "validation_only",
        "model": model_file.name,
        "model_path": model_path,
        "samples": samples,
        "split": "VAL",
        "device": device,
    })

    model = WrappedModel.load_model(model_file.as_posix(), inference_config=inference_config)
    model.optimize_for_inference()

    user_logger.info(f"[RF-DETR VAL] Running on {len(dataset_val.samples)} validation images")
    prediction_dataset = run_inference_on_dataset(dataset=dataset_val, model=model)

    metrics = metric_calculations(prediction_dataset=prediction_dataset)
    for metric_name, metric_value in metrics.items():
        logger.log_metric(metric_name, metric_value, step=0)

    output_dir = logger._path_artifacts()
    drop_columns = [SampleField.FILE_PATH, SampleField.VIDEO_INFO, SampleField.CAMERA_INFO, SampleField.META]
    prediction_dataset.samples = prediction_dataset.samples.drop(drop_columns, strict=False)
    prediction_dataset.write_annotations(output_dir)

    user_logger.info(f"[RF-DETR VAL] Output written to: {output_dir}")
    return logger


def get_dataset_task_from_model_primitive(
    dataset: HafniaDataset,
    model_primitive: Type[Primitive],
    task_name: Optional[str] = None,
) -> TaskInfo:
    matching_tasks = dataset.info.get_tasks_by_primitive(model_primitive)
    if len(matching_tasks) == 1:
        return matching_tasks[0]
    if len(matching_tasks) == 0:
        available = [str(t.primitive.__name__) for t in dataset.info.tasks]
        raise ValueError(f"Required primitive not found. Available: {available}")
    if task_name is None:
        names = [t.name for t in matching_tasks]
        raise ValueError(f"Multiple tasks found; specify --task-name. Matching tasks: {names}")
    selected = dataset.info.get_task_by_name(task_name)
    if selected.primitive != model_primitive:
        raise ValueError(f"Task '{task_name}' has the wrong primitive")
    return selected


if __name__ == "__main__":
    schema_path = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL, order=3)
    user_logger.info(f"Launch schema saved to: {schema_path}")
    app()
