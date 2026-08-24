"""Small PyTorch classifier trained only on frozen event-level features."""

from __future__ import annotations

import io
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import __version__ as safetensors_version
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from torch import nn

from earnings_call_analyzer.storage import (
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
)

MODEL_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    hidden_dimension: int = 128
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    maximum_epochs: int = 50
    patience: int = 7
    minimum_improvement: float = 1e-5
    random_seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.hidden_dimension < 1:
            raise ValueError("hidden_dimension must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.batch_size < 1 or self.maximum_epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, maximum_epochs, and patience must be positive")
        if self.minimum_improvement < 0.0:
            raise ValueError("minimum_improvement must be non-negative")
        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: cpu, cuda, mps")


@dataclass(frozen=True, slots=True)
class FeatureStandardizer:
    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean)
        scale = np.asarray(self.scale)
        if mean.ndim != 1 or mean.size == 0 or scale.shape != mean.shape:
            raise ValueError("standardizer arrays must be aligned one-dimensional vectors")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("standardizer arrays must be finite")
        if np.any(scale <= 0.0):
            raise ValueError("standardizer scale must be strictly positive")

    @classmethod
    def fit(cls, training_features: np.ndarray) -> FeatureStandardizer:
        matrix = _validated_matrix(training_features, "training_features")
        mean = matrix.mean(axis=0, dtype=np.float64)
        scale = matrix.std(axis=0, dtype=np.float64)
        scale[scale < 1e-8] = 1.0
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, features: np.ndarray) -> np.ndarray:
        matrix = _validated_matrix(features, "features")
        if matrix.shape[1] != self.mean.size:
            raise ValueError("feature dimension does not match the fitted standardizer")
        return ((matrix - self.mean) / self.scale).astype(np.float32)


class EventDirectionClassifier(nn.Module):
    """A deliberately small MLP; the upstream transformer remains frozen."""

    def __init__(self, input_dimension: int, hidden_dimension: int, dropout: float) -> None:
        super().__init__()
        if input_dimension < 1 or hidden_dimension < 1:
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        self.input_dimension = input_dimension
        self.hidden_dimension = hidden_dimension
        self.dropout = dropout
        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass(frozen=True, slots=True)
class FitResult:
    model: EventDirectionClassifier
    standardizer: FeatureStandardizer
    best_epoch: int
    best_validation_loss: float
    history: tuple[Mapping[str, float | int], ...]


@dataclass(frozen=True, slots=True)
class EventModelBundle:
    fit: FitResult
    calibration_parameters: Mapping[str, float]

    def predict_probabilities(
        self, features: np.ndarray, *, batch_size: int = 256
    ) -> np.ndarray:
        raw = predict_probabilities(self.fit, features, batch_size=batch_size)
        return apply_sigmoid_calibration(raw, self.calibration_parameters)


def _validated_matrix(features: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty two-dimensional matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _validated_labels(labels: Sequence[int], expected_count: int, name: str) -> np.ndarray:
    array = np.asarray(labels, dtype=np.int64)
    if array.shape != (expected_count,) or np.any((array != 0) & (array != 1)):
        raise ValueError(f"{name} must be an aligned binary vector")
    return array


def _training_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return torch.device(name)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def _mean_loss(
    model: EventDirectionClassifier,
    features: torch.Tensor,
    labels: torch.Tensor,
    loss_function: nn.Module,
) -> float:
    model.eval()
    with torch.inference_mode():
        return float(loss_function(model(features), labels).item())


def fit_event_classifier(
    training_features: np.ndarray,
    training_labels: Sequence[int],
    validation_features: np.ndarray,
    validation_labels: Sequence[int],
    *,
    config: TrainingConfig | None = None,
) -> FitResult:
    """Fit preprocessing and weights on train, with early stopping on validation only."""

    config = config or TrainingConfig()
    raw_train = _validated_matrix(training_features, "training_features")
    raw_validation = _validated_matrix(validation_features, "validation_features")
    if raw_train.shape[1] != raw_validation.shape[1]:
        raise ValueError("training and validation feature dimensions do not match")
    train_labels = _validated_labels(training_labels, raw_train.shape[0], "training_labels")
    validation_labels_array = _validated_labels(
        validation_labels, raw_validation.shape[0], "validation_labels"
    )
    standardizer = FeatureStandardizer.fit(raw_train)
    train = standardizer.transform(raw_train)
    validation = standardizer.transform(raw_validation)

    _seed_everything(config.random_seed)
    device = _training_device(config.device)
    model = EventDirectionClassifier(
        input_dimension=train.shape[1],
        hidden_dimension=config.hidden_dimension,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss()
    train_tensor = torch.from_numpy(train)
    train_label_tensor = torch.from_numpy(train_labels.astype(np.float32))
    validation_tensor = torch.from_numpy(validation).to(device)
    validation_label_tensor = torch.from_numpy(
        validation_labels_array.astype(np.float32)
    ).to(device)
    generator = torch.Generator().manual_seed(config.random_seed)

    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[Mapping[str, float | int]] = []
    for epoch in range(1, config.maximum_epochs + 1):
        model.train()
        permutation = torch.randperm(train.shape[0], generator=generator)
        total_loss = 0.0
        for start in range(0, train.shape[0], config.batch_size):
            indices = permutation[start : start + config.batch_size]
            batch_features = train_tensor[indices].to(device)
            batch_labels = train_label_tensor[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(indices)
        validation_loss = _mean_loss(
            model, validation_tensor, validation_label_tensor, loss_function
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": total_loss / train.shape[0],
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss - config.minimum_improvement:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("training did not produce a valid model state")
    model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    return FitResult(
        model=model,
        standardizer=standardizer,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        history=tuple(history),
    )


def predict_probabilities(
    result: FitResult, features: np.ndarray, *, batch_size: int = 256
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    standardized = result.standardizer.transform(features)
    probabilities: list[np.ndarray] = []
    result.model.eval()
    with torch.inference_mode():
        for start in range(0, standardized.shape[0], batch_size):
            batch = torch.from_numpy(standardized[start : start + batch_size])
            probabilities.append(torch.sigmoid(result.model(batch)).numpy())
    return np.concatenate(probabilities).astype(np.float64)


def apply_sigmoid_calibration(
    probabilities: np.ndarray, parameters: Mapping[str, float]
) -> np.ndarray:
    try:
        coefficient = float(parameters["coefficient"])
        intercept = float(parameters["intercept"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("calibration requires finite coefficient and intercept") from exc
    if not np.isfinite(coefficient) or not np.isfinite(intercept):
        raise ValueError("calibration requires finite coefficient and intercept")
    probability = np.asarray(probabilities, dtype=np.float64)
    if probability.ndim != 1 or probability.size == 0:
        raise ValueError("calibration probabilities must be a non-empty vector")
    if np.any((probability < 0.0) | (probability > 1.0)):
        raise ValueError("calibration probabilities must lie in [0, 1]")
    clipped = np.clip(probability, 1e-8, 1.0 - 1e-8)
    logits = np.log(clipped / (1.0 - clipped))
    calibrated_logits = coefficient * logits + intercept
    calibrated = np.empty_like(calibrated_logits)
    positive = calibrated_logits >= 0.0
    calibrated[positive] = 1.0 / (1.0 + np.exp(-calibrated_logits[positive]))
    exponent = np.exp(calibrated_logits[~positive])
    calibrated[~positive] = exponent / (1.0 + exponent)
    return calibrated


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def save_event_model(
    result: FitResult,
    *,
    output_dir: Path,
    training_config: TrainingConfig,
    calibration_parameters: Mapping[str, float],
    provenance: Mapping[str, str],
) -> Path:
    """Write a non-pickle checkpoint, preprocessing state, and hash manifest."""

    output_dir.mkdir(parents=True, exist_ok=True)
    state = {
        name: value.detach().contiguous().cpu()
        for name, value in result.model.state_dict().items()
    }
    atomic_write_bytes(output_dir / "event_model.safetensors", save_safetensors(state))
    atomic_write_bytes(output_dir / "feature_mean.npy", _npy_bytes(result.standardizer.mean))
    atomic_write_bytes(output_dir / "feature_scale.npy", _npy_bytes(result.standardizer.scale))
    artifact_names = ("event_model.safetensors", "feature_mean.npy", "feature_scale.npy")
    try:
        validated_calibration = {
            "coefficient": float(calibration_parameters["coefficient"]),
            "intercept": float(calibration_parameters["intercept"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("calibration requires coefficient and intercept") from exc
    if not all(np.isfinite(value) for value in validated_calibration.values()):
        raise ValueError("calibration parameters must be finite")
    manifest = {
        "architecture": {
            "dropout": result.model.dropout,
            "hidden_dimension": result.model.hidden_dimension,
            "input_dimension": result.model.input_dimension,
        },
        "artifacts": {
            name: {"sha256": sha256_file(output_dir / name)} for name in artifact_names
        },
        "best_epoch": result.best_epoch,
        "best_validation_loss": result.best_validation_loss,
        "calibration_parameters": validated_calibration,
        "frameworks": {
            "numpy": np.__version__,
            "safetensors": safetensors_version,
            "torch": torch.__version__,
        },
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "preprocessing_fit": "training_split_only",
        "provenance": dict(sorted(provenance.items())),
        "training_configuration": asdict(training_config),
    }
    manifest_path = output_dir / "model_manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def load_event_model(directory: Path) -> EventModelBundle:
    manifest_path = directory / "model_manifest.json"
    try:
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"unable to read model manifest at {manifest_path}: {exc}") from exc
    if manifest.get("model_schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("unsupported event-model schema version")
    artifacts = manifest.get("artifacts", {})
    for name in ("event_model.safetensors", "feature_mean.npy", "feature_scale.npy"):
        expected_hash = artifacts.get(name, {}).get("sha256")
        if not isinstance(expected_hash, str) or sha256_file(directory / name) != expected_hash:
            raise ValueError(f"model artifact hash mismatch: {name}")
    architecture = manifest["architecture"]
    model = EventDirectionClassifier(
        input_dimension=int(architecture["input_dimension"]),
        hidden_dimension=int(architecture["hidden_dimension"]),
        dropout=float(architecture["dropout"]),
    )
    state = load_safetensors((directory / "event_model.safetensors").read_bytes())
    model.load_state_dict(state, strict=True)
    model.eval()
    standardizer = FeatureStandardizer(
        mean=np.load(directory / "feature_mean.npy", allow_pickle=False),
        scale=np.load(directory / "feature_scale.npy", allow_pickle=False),
    )
    if standardizer.mean.size != model.input_dimension:
        raise ValueError("model and standardizer feature dimensions do not match")
    fit = FitResult(
        model=model,
        standardizer=standardizer,
        best_epoch=int(manifest["best_epoch"]),
        best_validation_loss=float(manifest["best_validation_loss"]),
        history=(),
    )
    calibration = manifest.get("calibration_parameters")
    if not isinstance(calibration, dict):
        raise ValueError("model manifest is missing calibration parameters")
    apply_sigmoid_calibration(np.asarray([0.5]), calibration)
    return EventModelBundle(fit=fit, calibration_parameters=calibration)
