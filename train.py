import argparse
from datetime import datetime, timezone
import hashlib
import json
import random
import shutil
from pathlib import Path

from tensorflow.keras import Model, layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import CSVLogger
from tensorflow.keras.utils import set_random_seed

from reporting import save_training_history, write_evaluation

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "dataset" / "Train"
VALIDATION_DIR = BASE_DIR / "dataset" / "Test"
OUTPUT_DIR = BASE_DIR
SPLIT_DIR = OUTPUT_DIR / "temp_random_split"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_image_paths(data_dir: Path):
    image_paths = []
    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        image_paths.append(path)

    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {data_dir}")

    return image_paths


def infer_label(image_path: Path, data_dir: Path) -> str:
    # infer label from the parent folder when class-based folders exist
    if image_path.parent != data_dir:
        label = image_path.parent.name
        if label:
            return label

    name = image_path.name.lower()
    if "front" in name:
        return "front"
    if "back" in name:
        return "back"
    if "top" in name:
        return "top"
    if "bottom" in name or "buttom" in name:
        return "bottom"
    if "left" in name:
        return "left"
    if "right" in name:
        return "right"

    raise ValueError(
        f"Unable to infer label for '{image_path.name}'.\n"
        "Filenames must include a label such as 'front', 'back', 'top', 'bottom', 'left', or 'right', or images must be inside class folders."
    )


def split_dataset(image_paths, data_dir: Path):
    grouped_paths = {}
    for image_path in image_paths:
        label = infer_label(image_path, data_dir)
        grouped_paths.setdefault(label, []).append(image_path)

    train_paths = []
    test_paths = []

    for label, paths in grouped_paths.items():
        shuffled = paths[:]
        random.Random(SEED).shuffle(shuffled)
        split_index = max(1, int(len(shuffled) * 0.8))
        train_paths.extend(shuffled[:split_index])
        test_paths.extend(shuffled[split_index:])

    random.Random(SEED).shuffle(train_paths)
    random.Random(SEED + 1).shuffle(test_paths)

    return train_paths, test_paths


def prepare_split_folders(train_paths, test_paths):
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    train_dir = SPLIT_DIR / "train"
    test_dir = SPLIT_DIR / "test"

    labels = sorted({infer_label(path, TRAIN_DIR) for path in train_paths + test_paths})
    for label in labels:
        (train_dir / label).mkdir(parents=True, exist_ok=True)
        (test_dir / label).mkdir(parents=True, exist_ok=True)

    for image_path in train_paths:
        label = infer_label(image_path, TRAIN_DIR)
        destination = train_dir / label / image_path.name
        shutil.copy2(image_path, destination)

    for image_path in test_paths:
        label = infer_label(image_path, TRAIN_DIR)
        destination = test_dir / label / image_path.name
        shutil.copy2(image_path, destination)

    return train_dir, test_dir


def create_generator(directory: Path, generator: ImageDataGenerator, shuffle: bool, batch_size=BATCH_SIZE, classes=None):
    return generator.flow_from_directory(
        directory,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=classes,
        shuffle=shuffle,
        seed=SEED,
    )


def train_model(epochs=EPOCHS, batch_size=BATCH_SIZE, output_dir=None):
    set_random_seed(SEED)
    run_dir = Path(output_dir) if output_dir else OUTPUT_DIR / "reports" / "training" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("Choose an empty output directory to keep separate training runs distinct.")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training dataset directory not found: {TRAIN_DIR}")

    use_validation_dir = VALIDATION_DIR.exists() and any(VALIDATION_DIR.iterdir())
    if use_validation_dir:
        print(f"Using class-based validation from: {VALIDATION_DIR}")
    else:
        print("No class-based validation folder found. Falling back to random split from TRAIN set.")

    image_paths = collect_image_paths(TRAIN_DIR)

    if use_validation_dir:
        train_dir = TRAIN_DIR
        val_dir = VALIDATION_DIR
        train_generator = create_generator(
            train_dir,
            ImageDataGenerator(
                rescale=1.0 / 255.0,
                rotation_range=20,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
            ),
            shuffle=True,
            batch_size=batch_size,
        )
        print("Validation-only directories excluded:", sorted(p.name for p in val_dir.iterdir() if p.is_dir() and p.name not in train_generator.class_indices))
        val_generator = create_generator(
            val_dir,
            ImageDataGenerator(rescale=1.0 / 255.0),
            shuffle=False,
            batch_size=batch_size,
            classes=list(train_generator.class_indices),
        )
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {val_generator.samples}")
    else:
        train_paths, test_paths = split_dataset(image_paths, TRAIN_DIR)
        train_dir, val_dir = prepare_split_folders(train_paths, test_paths)
        print(f"Training samples: {len(train_paths)}")
        print(f"Validation samples: {len(test_paths)}")

        train_generator = create_generator(
            train_dir,
            ImageDataGenerator(
                rescale=1.0 / 255.0,
                rotation_range=20,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
            ),
            shuffle=True,
            batch_size=batch_size,
        )
        val_generator = create_generator(
            val_dir,
            ImageDataGenerator(rescale=1.0 / 255.0),
            shuffle=False,
            batch_size=batch_size,
            classes=list(train_generator.class_indices),
        )

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=IMAGE_SIZE + (3,),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=IMAGE_SIZE + (3,))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(train_generator.num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        callbacks=[CSVLogger(str(run_dir / "training_history.csv"))],
        verbose=1,
    )

    final_val_accuracy = history.history["val_accuracy"][-1]
    print(f"Final validation accuracy: {final_val_accuracy:.4f}")

    model_path = run_dir / "model.h5"
    model.save(model_path)

    with open(run_dir / "classes.json", "w", encoding="utf-8") as handle:
        json.dump(train_generator.class_indices, handle, indent=2)

    print("Model saved to:", model_path)

    save_training_history(history.history, run_dir)
    val_generator.reset()
    probabilities = model.predict(val_generator, verbose=1)
    class_names = sorted(train_generator.class_indices, key=train_generator.class_indices.get)
    report = write_evaluation(
        val_generator.classes, probabilities, class_names, val_generator.filenames, run_dir,
        metadata={
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": str(model_path.resolve()),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "epochs": epochs, "batch_size": batch_size, "seed": SEED,
            "train_directory": str(train_dir.resolve()),
            "validation_directory": str(val_dir.resolve()),
            "preprocessing": {"size": list(IMAGE_SIZE), "color": "RGB", "interpolation": "nearest", "scaling": "1/255"},
            "caveat": "These images supported validation monitoring during this new training run. This is not an independent test. The curves and metrics describe this run's model, not an earlier saved checkpoint.",
        },
    )
    print(f"Evaluated accuracy: {100 * report['accuracy']:.2f}%")
    print("Results and graphs:", run_dir.resolve() / "report.html")

    if not use_validation_dir and SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a new corn classifier and save measured learning curves and evaluation graphs.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output", type=Path, help="New output folder, default: timestamp under reports/training.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    train_model(args.epochs, args.batch_size, args.output)
