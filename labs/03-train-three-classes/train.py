#!/usr/bin/env python3
"""Train and evaluate a small three-class flower classifier, then export LiteRT assets."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

CLASSES = ("daisy", "dandelion", "sunflowers")
SPLIT_SIZES = {"train": 70, "validation": 20, "test": 25}
IMAGE_SIZE = 96
SEED = 1701


def load_splits(path):
    data = defaultdict(list)
    manifest = defaultdict(list)
    by_class = defaultdict(dict)
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if member.isfile() and len(parts) == 3 and parts[1] in CLASSES and parts[2].endswith(".jpg"):
                with archive.extractfile(member) as image_file:
                    by_class[parts[1]][member.name] = image_file.read()

    rng = random.Random(SEED)
    seen = set()
    for label, name in enumerate(CLASSES):
        candidates = sorted(by_class[name])
        rng.shuffle(candidates)
        for split, count in SPLIT_SIZES.items():
            accepted = 0
            while accepted < count:
                if not candidates:
                    raise ValueError(f"Not enough unique images in {name}")
                image_path = candidates.pop()
                image_bytes = by_class[name][image_path]
                digest = sha256(image_bytes).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                with Image.open(BytesIO(image_bytes)) as image:
                    pixels = ImageOps.exif_transpose(image).convert("RGB").resize(
                        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
                    )
                    data[split].append((np.asarray(pixels, dtype=np.uint8), label))
                manifest[split].append({"path": image_path, "sha256": digest, "label": name})
                accepted += 1
    return data, manifest


def make_model(weights):
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), alpha=0.35, include_top=False, weights=weights
    )
    backbone.trainable = False
    inputs = tf.keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="rgb")
    features = backbone(inputs, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="scores")(pooled)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.002),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def tensor(pixels):
    return (np.asarray(pixels, dtype=np.float32) - np.float32(127.5)) / np.float32(127.5)


def train(archive, directory, weights):
    tf.keras.utils.set_random_seed(SEED)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.experimental.enable_op_determinism()
    data, manifest = load_splits(archive)
    directory.mkdir(parents=True, exist_ok=True)
    assets = directory / "android-assets"
    assets.mkdir(exist_ok=True)
    model = make_model(weights)
    arrays = {name: (tensor([row[0] for row in rows]), np.array([row[1] for row in rows]))
              for name, rows in data.items()}
    history = model.fit(
        *arrays["train"], validation_data=arrays["validation"], epochs=8, batch_size=16,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=2,
    )
    model.save(directory / "flowers.keras")
    saved = directory / "saved-model"
    shape = (1, IMAGE_SIZE, IMAGE_SIZE, 3)
    model.export(saved, input_signature=[tf.TensorSpec(shape, tf.float32, name="rgb")], verbose=False)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    lite_model = converter.convert()
    (assets / "flowers.tflite").write_bytes(lite_model)
    (assets / "flowers-labels.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    interpreter = tf.lite.Interpreter(model_content=lite_model, num_threads=1)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    test_input, test_labels = arrays["test"]
    keras_scores = model.predict(test_input, verbose=0)
    mobile_scores = []
    for example in test_input:
        interpreter.set_tensor(input_index, example[np.newaxis, ...])
        interpreter.invoke()
        mobile_scores.append(interpreter.get_tensor(output_index)[0])
    mobile_scores = np.array(mobile_scores)
    picked = mobile_scores.argmax(axis=1)
    confusion = tf.math.confusion_matrix(test_labels, picked, num_classes=len(CLASSES)).numpy()

    fixtures = []
    for index in range(0, len(test_labels), SPLIT_SIZES["test"]):
        label = CLASSES[test_labels[index]]
        relative = f"flowers-{label}.png"
        Image.fromarray(data["test"][index][0]).save(assets / relative)
        fixtures.append({"file": relative, "label": label, "scores": mobile_scores[index].tolist()})
    result = {
        "labels": CLASSES,
        "seed": SEED,
        "samples": {name: len(rows) for name, rows in data.items()},
        "params": {"total": model.count_params(), "trainable": sum(int(np.prod(w.shape)) for w in model.trainable_weights)},
        "history": history.history,
        "keras_test_accuracy": float(np.mean(keras_scores.argmax(axis=1) == test_labels)),
        "litert_test_accuracy": float(np.mean(picked == test_labels)),
        "export_max_score_difference": float(np.max(np.abs(keras_scores - mobile_scores))),
        "test_confusion_matrix": confusion.tolist(),
        "model_bytes": len(lite_model),
        "fixtures": fixtures,
    }
    (directory / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="TensorFlow flower_photos.tgz")
    parser.add_argument("output", type=Path, help="Directory for the model, fixtures, and metrics")
    parser.add_argument("--weights", default="imagenet", help="Optional local MobileNetV2 ImageNet weights file")
    args = parser.parse_args()
    train(args.archive, args.output, args.weights)
