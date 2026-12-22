from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "Data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
TRAIN_IMAGES = DATASET_DIR / "train" / "images"
TRAIN_LABELS = DATASET_DIR / "train" / "labels"
VAL_IMAGES = DATASET_DIR / "validation" / "images"
VAL_LABELS = DATASET_DIR / "validation" / "labels"
TEST_VIDEOS = DATASET_DIR / "test" / "test-videos"
DATA_YAML = DATASET_DIR / "data.yaml"
TRAINING_YAML = OUTPUT_DIR / "sitegaurd_dataset.yaml"


def get_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_class_names() -> dict[int, str]:
    import yaml

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data_config = yaml.safe_load(f)

    names = data_config["names"]
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return dict(enumerate(names))


def write_training_yaml() -> Path:
    import yaml
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_config = {
        "data": DATASET_DIR.as_posix(),
        "train": TRAIN_IMAGES.as_posix(),
        "val": VAL_IMAGES.as_posix(),
        "names": load_class_names(),
    }

    with open(TRAINING_YAML, "w", encoding="utf-8") as f:
        yaml.dump(train_config, f)

    return TRAINING_YAML
