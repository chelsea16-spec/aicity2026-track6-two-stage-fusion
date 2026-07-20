from pathlib import Path
from typing import Annotated, Optional

import torch
from cyclopts import App, Parameter
from hafnia.dataset.benchmark.benchmark import run_inference_on_dataset
from hafnia.dataset.dataset_names import SampleField
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.primitives import Bbox
from hafnia.log import user_logger

from scripts.train_deimv2 import (
    DEIMv2WrappedModel,
    get_dataset_task_from_model_primitive,
)


app = App(
    name="inference_sample_deimv2",
    help="Run a DEIMv2 checkpoint on a local Hafnia sample dataset.",
)


@app.default
def main(
    sample_dataset_path: Annotated[
        str,
        Parameter(
            help=(
                "Path to the local sample dataset root. "
                "The folder should contain data/, annotations.jsonl, "
                "annotations.parquet, and dataset_info.json."
            )
        ),
    ],
    checkpoint_path: Annotated[
        str,
        Parameter(help="Path to the trained DEIMv2 .pth checkpoint."),
    ],
    config_path: Annotated[
        str,
        Parameter(help="DEIMv2 config file matching the checkpoint."),
    ] = "third_party/DEIMv2/configs/deimv2/aicity_deimv2_dinov3_l.yml",
    output_dir: Annotated[
        str,
        Parameter(help="Directory used to save prediction annotations."),
    ] = "outputs/deimv2_sample",
    threshold: Annotated[
        float,
        Parameter(help="Prediction confidence threshold."),
    ] = 0.05,
    task_name: Annotated[
        Optional[str],
        Parameter(help="Optional dataset task name when multiple Bbox tasks exist."),
    ] = None,
    samples: Annotated[
        Optional[int],
        Parameter(help="Optional number of samples for a quick test run."),
    ] = None,
) -> str:
    dataset_dir = Path(sample_dataset_path).expanduser().resolve()
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    config = Path(config_path).expanduser().resolve()
    output_path = Path(output_dir).expanduser().resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Sample dataset folder not found: {dataset_dir}")

    required_paths = [
        dataset_dir / "data",
        dataset_dir / "annotations.jsonl",
        dataset_dir / "annotations.parquet",
        dataset_dir / "dataset_info.json",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "The sample dataset is incomplete. Missing:\n- "
            + "\n- ".join(missing)
        )

    if not checkpoint.exists():
        raise FileNotFoundError(f"DEIMv2 checkpoint not found: {checkpoint}")

    if checkpoint.suffix.lower() != ".pth":
        raise ValueError(
            "DEIMv2 should be loaded from a trained .pth checkpoint."
        )

    if not config.exists():
        raise FileNotFoundError(f"DEIMv2 config not found: {config}")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")

    if samples is not None and samples <= 0:
        raise ValueError("--samples must be greater than 0.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    user_logger.info(f"CUDA available: {torch.cuda.is_available()}")
    user_logger.info(f"Using device: {device}")
    user_logger.info(f"Loading sample dataset from: {dataset_dir}")

    # The downloadable Hafnia sample dataset is already a complete dataset.
    # Do not create a hidden validation split here.
    dataset = HafniaDataset.from_path(dataset_dir.as_posix())

    if samples is not None:
        dataset = dataset.select_samples(n_samples=samples)

    task_info = get_dataset_task_from_model_primitive(
        dataset=dataset,
        model_primitive=Bbox,
        task_name=task_name,
    )

    user_logger.info(f"Loading DEIMv2 config from: {config}")
    user_logger.info(f"Loading DEIMv2 checkpoint from: {checkpoint}")

    model = DEIMv2WrappedModel(
        config_path=config.as_posix(),
        checkpoint_path=checkpoint,
        task=task_info,
        threshold=threshold,
        device=device,
    )
    model.optimize_for_inference()

    user_logger.info(
        f"[DEIMv2 SAMPLE] Running inference on {len(dataset.samples)} images"
    )
    prediction_dataset = run_inference_on_dataset(
        dataset=dataset,
        model=model,
    )

    output_path.mkdir(parents=True, exist_ok=True)

    # FILE_PATH points to the original sample_dataset/data directory.
    # Hafnia would otherwise try to make it relative to output_path and fail.
    drop_columns = [
        SampleField.FILE_PATH,
        SampleField.VIDEO_INFO,
        SampleField.CAMERA_INFO,
        SampleField.META,
    ]
    prediction_dataset.samples = prediction_dataset.samples.drop(
        drop_columns,
        strict=False,
    )

    prediction_dataset.write_annotations(output_path)

    user_logger.info(
        f"[DEIMv2 SAMPLE] Prediction output written to: {output_path}"
    )
    return output_path.as_posix()


if __name__ == "__main__":
    app()
