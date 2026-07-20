from pathlib import Path
from typing import Annotated, Optional

import torch
from cyclopts import App, Parameter
from hafnia.dataset.benchmark.benchmark import run_inference_on_dataset
from hafnia.dataset.dataset_names import SampleField
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.log import user_logger

from trainer_object_detection.wrapped_model import InferenceConfig, WrappedModel


app = App(
    name="inference_sample_rfdetr",
    help="Run an RF-DETR Hafnia checkpoint on a local Hafnia sample dataset.",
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
    model_path: Annotated[
        str,
        Parameter(
            help=(
                "Path to the RF-DETR Hafnia model archive, "
                "for example checkpoint_best_total.zip."
            )
        ),
    ],
    output_dir: Annotated[
        str,
        Parameter(help="Directory used to save prediction annotations."),
    ] = "outputs/rfdetr_sample",
    samples: Annotated[
        Optional[int],
        Parameter(help="Optional number of samples for a quick test run."),
    ] = None,
    inference_config: Annotated[
        Optional[InferenceConfig],
        Parameter(help="Optional RF-DETR inference configuration."),
    ] = None,
) -> str:
    dataset_dir = Path(sample_dataset_path).expanduser().resolve()
    model_file = Path(model_path).expanduser().resolve()
    output_path = Path(output_dir).expanduser().resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Sample dataset folder not found: {dataset_dir}")

    required_files = [
        dataset_dir / "data",
        dataset_dir / "annotations.jsonl",
        dataset_dir / "annotations.parquet",
        dataset_dir / "dataset_info.json",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "The sample dataset is incomplete. Missing:\n- "
            + "\n- ".join(missing)
        )

    if not model_file.exists():
        raise FileNotFoundError(f"RF-DETR model archive not found: {model_file}")

    if model_file.suffix.lower() != ".zip":
        raise ValueError(
            "RF-DETR should be loaded from the Hafnia .zip model archive, "
            "not directly from the inner .pth file."
        )

    user_logger.info(f"CUDA available: {torch.cuda.is_available()}")
    user_logger.info(f"Loading sample dataset from: {dataset_dir}")

    # The downloadable Hafnia sample dataset is already a complete dataset.
    # Do not call create_split_dataset(SplitName.VAL), because this is not the
    # hidden validation set.
    dataset = HafniaDataset.from_path(dataset_dir.as_posix())

    if samples is not None:
        if samples <= 0:
            raise ValueError("--samples must be greater than 0.")
        dataset = dataset.select_samples(n_samples=samples)

    inference_config = inference_config or InferenceConfig()

    user_logger.info(f"Loading RF-DETR model from: {model_file}")
    model = WrappedModel.load_model(
        model_file.as_posix(),
        inference_config=inference_config,
    )
    model.optimize_for_inference()

    user_logger.info(
        f"[RF-DETR SAMPLE] Running inference on {len(dataset.samples)} images"
    )
    prediction_dataset = run_inference_on_dataset(
        dataset=dataset,
        model=model,
    )

    # Remove FILE_PATH before writing. The original sample images remain in the
    # sample dataset folder, while Hafnia writes only annotations to output_dir.
    prediction_dataset.samples = prediction_dataset.samples.drop(
        [SampleField.FILE_PATH],
        strict=False,
    )

    output_path.mkdir(parents=True, exist_ok=True)
    prediction_dataset.write_annotations(output_path)

    user_logger.info(
        f"[RF-DETR SAMPLE] Prediction output written to: {output_path}"
    )
    return output_path.as_posix()


if __name__ == "__main__":
    app()
