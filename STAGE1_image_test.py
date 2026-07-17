#!/usr/bin/env python3
"""
GrainSense - Stage 1: Static Image Prediction Test
=====================================================
Runs the grain classification model on a single image (or a folder of
images) instead of the live camera feed. Useful for isolating whether a
wrong prediction is a MODEL problem or a CAMERA/LIGHTING/FRAMING problem.

Same backend auto-detection as the live camera script:
    .keras / .h5   -> TensorFlow/Keras
    .pth / .pt     -> PyTorch (needs --arch)
    .tflite        -> TFLite (Flex delegate attempted)

SWITCHING MODELS
----------------
To test a different model, just change MODEL_PATH (and CLASSES_PATH if the
class list differs) in the CONFIG block below, then run with no arguments:

    python3 STAGE1_image_test.py --image test.jpg

CLI flags always override the CONFIG block, so you can also do:

    python3 STAGE1_image_test.py \
        --model best_CBAM_MobileNetV2.keras \
        --classes class_names.txt \
        --image test.jpg

    # Whole folder of images (batch test)
    python3 STAGE1_image_test.py \
        --model best_CBAM_MobileNetV2.keras \
        --classes class_names.txt \
        --folder /path/to/test_images/

    # PyTorch model
    python3 STAGE1_image_test.py \
        --model model.pth --classes class_names.txt --image test.jpg \
        --arch efficientnet-b3 --img-size 300

WHAT TO LOOK FOR
-----------------
- If a wrong prediction is still >90% confident -> likely a genuine model
  problem (bad training data for that class, or a class the model
  struggles with). Check the confusion matrix from training.
- If the correct class shows up in the top-3 with a close confidence to
  the top prediction -> likely a borderline/ambiguous image, not a
  broken model.
- If predictions on a clean, well-lit, cropped test image are correct,
  but the SAME grain is misclassified on the live camera feed -> the
  problem is almost certainly lighting, framing, camera resolution, or
  motion blur, not the model itself. Compare a saved camera frame
  against a clean reference photo of the same grain.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2

# =============================================================================
# CONFIG — edit these to switch models without touching any code below.
# CLI flags (--model / --classes / --image / --folder) override these.
# =============================================================================
MODEL_PATH = "best_MobileNetV2.keras"     # any .keras/.h5/.pth/.pt/.tflite file
CLASSES_PATH = "class_names.txt"          # must match the training class order
IMAGE_PATH = None                         # e.g. "test.jpg" (single-image mode)
FOLDER_PATH = None                        # e.g. "test_images/" (batch mode)


def load_class_names(path: str) -> list:
    p = Path(path)
    if not p.exists():
        print(f"ERROR: class names file not found: {path}")
        sys.exit(1)
    with open(p, "r") as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        print(f"ERROR: class names file is empty: {path}")
        sys.exit(1)
    return names


def softmax_if_needed(output: np.ndarray) -> np.ndarray:
    if not np.isclose(output.sum(), 1.0, atol=0.05) or (output < 0).any():
        exp = np.exp(output - np.max(output))
        output = exp / exp.sum()
    return output


# ---------------------------------------------------------------------------
# Custom Keras layers/blocks used by the CBAM / I-CBAM / LE-CBAM / MSCA-CBAM
# attention variants trained in Grain_Classifier_2_1.ipynb. These MUST be
# registered as custom_objects (and loaded with safe_mode=False, since the
# attention blocks use Lambda layers) or loading any *_CBAM_*.keras /
# *_ICBAM_*.keras / *_LE-CBAM_*.keras / *_MSCA-CBAM_*.keras checkpoint will
# raise an error. Plain baseline checkpoints (no attention) load fine either
# way, so it's safe to always pass these.
# ---------------------------------------------------------------------------
def _build_keras_custom_objects():
    import tensorflow as tf
    from tensorflow.keras import layers, backend as K

    class ChannelPool(layers.Layer):
        def call(self, inputs):
            avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
            max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
            return tf.concat([avg_pool, max_pool], axis=-1)

        def get_config(self):
            return super().get_config()

    def channel_attention_mask(input_feature, ratio=8):
        channel = tf.keras.backend.int_shape(input_feature)[-1]
        shared_layer_one = layers.Dense(channel // ratio, activation='relu', use_bias=True)
        shared_layer_two = layers.Dense(channel, use_bias=True)

        avg_pool = layers.GlobalAveragePooling2D()(input_feature)
        avg_pool = shared_layer_two(shared_layer_one(avg_pool))

        max_pool = layers.GlobalMaxPooling2D()(input_feature)
        max_pool = shared_layer_two(shared_layer_one(max_pool))

        cbam_feature = layers.Add()([avg_pool, max_pool])
        cbam_feature = layers.Activation('sigmoid')(cbam_feature)
        return layers.Reshape((1, 1, channel))(cbam_feature)

    def spatial_attention_mask(input_feature):
        concat = ChannelPool()(input_feature)
        return layers.Conv2D(1, kernel_size=7, padding='same',
                              activation='sigmoid', name='spatial_conv')(concat)

    def cbam_block(x):
        ch_mask = channel_attention_mask(x)
        ch_out = layers.Multiply()([x, ch_mask])
        sp_mask = spatial_attention_mask(ch_out)
        sp_out = layers.Multiply()([ch_out, sp_mask])
        return layers.Add()([x, sp_out])

    def icbam_block(x):
        ch_mask = channel_attention_mask(x)
        ch_out = layers.Multiply()([x, ch_mask])
        sp_mask = spatial_attention_mask(x)
        sp_out = layers.Multiply()([x, sp_mask])
        fusion = layers.Add()([ch_out, sp_out])
        return layers.Add()([x, fusion])

    def efficient_channel_attention(x):
        channel = x.shape[-1]
        avg_pool = layers.GlobalAveragePooling2D()(x)
        avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
        scale = layers.Conv2D(filters=channel, kernel_size=1, activation='sigmoid',
                               padding='same')(avg_pool)
        return layers.Multiply()([x, scale])

    def efficient_spatial_attention(x):
        avg_pool = layers.Lambda(lambda t: K.mean(t, axis=-1, keepdims=True))(x)
        max_pool = layers.Lambda(lambda t: K.max(t, axis=-1, keepdims=True))(x)
        concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
        scale = layers.Conv2D(1, kernel_size=3, padding='same', activation='sigmoid')(concat)
        return layers.Multiply()([x, scale])

    def le_cbam_block(x):
        x = efficient_channel_attention(x)
        x = efficient_spatial_attention(x)
        return x

    def context_channel_attention(x, ratio=8):
        channel = x.shape[-1]
        context = layers.GlobalAveragePooling2D()(x)
        context = layers.Dense(128, activation='relu')(context)
        context = layers.Dense(channel, activation='sigmoid')(context)
        context = layers.Reshape((1, 1, channel))(context)
        return layers.Multiply()([x, context])

    def multi_scale_spatial_attention(x):
        avg_pool = layers.Lambda(lambda t: K.mean(t, axis=-1, keepdims=True))(x)
        max_pool = layers.Lambda(lambda t: K.max(t, axis=-1, keepdims=True))(x)
        concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
        conv3 = layers.Conv2D(1, 3, padding='same', activation='sigmoid')(concat)
        conv5 = layers.Conv2D(1, 5, padding='same', activation='sigmoid')(concat)
        conv7 = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(concat)
        scale = layers.Add()([conv3, conv5, conv7])
        return layers.Multiply()([x, scale])

    def msca_cbam_block(x):
        x = context_channel_attention(x)
        x = multi_scale_spatial_attention(x)
        return x

    return {
        'ChannelPool': ChannelPool,
        'channel_attention_mask': channel_attention_mask,
        'spatial_attention_mask': spatial_attention_mask,
        'cbam_block': cbam_block,
        'icbam_block': icbam_block,
        'efficient_channel_attention': efficient_channel_attention,
        'efficient_spatial_attention': efficient_spatial_attention,
        'le_cbam_block': le_cbam_block,
        'context_channel_attention': context_channel_attention,
        'multi_scale_spatial_attention': multi_scale_spatial_attention,
        'msca_cbam_block': msca_cbam_block,
    }


# ---------------------------------------------------------------------------
# Backend: Keras (.keras / .h5)
# ---------------------------------------------------------------------------
class KerasBackend:
    name = "keras"

    def __init__(self, model_path: str, img_size_override: int = None):
        import tensorflow as tf
        custom_objects = _build_keras_custom_objects()
        # safe_mode=False is required because the CBAM/LE-CBAM/MSCA-CBAM
        # attention blocks use Lambda layers, which Keras refuses to
        # deserialize in "safe" mode.
        self.model = tf.keras.models.load_model(
            model_path, custom_objects=custom_objects, safe_mode=False
        )
        in_shape = self.model.input_shape
        self.input_h = img_size_override or int(in_shape[1])
        self.input_w = img_size_override or int(in_shape[2])
        print(f"[OK] Keras model loaded. Input size: {self.input_w}x{self.input_h}")

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_w, self.input_h))
        # Training pipeline applies tf.keras.layers.Rescaling(1./255) before
        # the model ever sees an image (see Grain_Classifier_2_1.ipynb,
        # "Normalization and Prefetching"). Skipping this here silently
        # produces near-random predictions since the model expects [0,1]
        # inputs, not raw [0,255] pixel values.
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        output = self.model.predict(input_data, verbose=0)[0]
        return softmax_if_needed(output)


# ---------------------------------------------------------------------------
# Backend: PyTorch (.pth / .pt)
# ---------------------------------------------------------------------------
class TorchBackend:
    name = "pytorch"

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, model_path: str, arch: str, num_classes: int, img_size: int):
        import torch
        from efficientnet_pytorch import EfficientNet

        self.torch = torch
        self.input_h = self.input_w = img_size

        self.model = EfficientNet.from_name(arch)
        self.model._fc = torch.nn.Linear(self.model._fc.in_features, num_classes)
        state_dict = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.eval()

        print(f"[OK] PyTorch model loaded ({arch}, {num_classes} classes). "
              f"Input size: {self.input_w}x{self.input_h}")

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_w, self.input_h))
        img = img.astype(np.float32) / 255.0
        img = (img - np.array(self.IMAGENET_MEAN)) / np.array(self.IMAGENET_STD)
        img = img.transpose(2, 0, 1)
        return np.expand_dims(img, axis=0).astype(np.float32)

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(input_data)
            output = self.model(tensor)
            output = self.torch.softmax(output, dim=1)[0].numpy()
        return output


# ---------------------------------------------------------------------------
# Backend: TFLite (.tflite)
# ---------------------------------------------------------------------------
class TFLiteBackend:
    name = "tflite"

    def __init__(self, model_path: str):
        try:
            from tflite_runtime.interpreter import Interpreter, load_delegate
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter, load_delegate

        try:
            flex_delegate = load_delegate("libtensorflowlite_flex_delegate.so")
            self.interpreter = Interpreter(model_path=model_path, experimental_delegates=[flex_delegate])
            print("[OK] Flex delegate loaded")
        except (ValueError, OSError) as e:
            print(f"[INFO] Flex delegate not loaded ({e}); trying plain interpreter")
            self.interpreter = Interpreter(model_path=model_path)

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        in_shape = self.input_details[0]["shape"]
        self.input_h, self.input_w = int(in_shape[1]), int(in_shape[2])
        self.input_dtype = self.input_details[0]["dtype"]
        print(f"[OK] TFLite model loaded. Input size: {self.input_w}x{self.input_h}")

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_w, self.input_h))
        if self.input_dtype == np.float32:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(self.input_dtype)
        return np.expand_dims(img, axis=0)

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        return softmax_if_needed(output)


def make_backend(model_path: str, args, num_classes: int):
    ext = Path(model_path).suffix.lower()
    if ext in (".keras", ".h5"):
        return KerasBackend(model_path, img_size_override=args.img_size)
    elif ext in (".pth", ".pt"):
        return TorchBackend(model_path, arch=args.arch, num_classes=num_classes,
                             img_size=args.img_size or 300)
    elif ext == ".tflite":
        return TFLiteBackend(model_path)
    else:
        print(f"ERROR: Unrecognized model extension '{ext}'.")
        sys.exit(1)


class GrainClassifier:
    def __init__(self, model_path: str, class_names_path: str, args):
        self.class_names = load_class_names(class_names_path)
        self.backend = make_backend(model_path, args, num_classes=len(self.class_names))
        print(f"[OK] Backend: {self.backend.name}")
        print(f"[OK] Classes ({len(self.class_names)}): {self.class_names}")

    def predict(self, frame_bgr: np.ndarray, top_k: int = 5):
        input_data = self.backend.preprocess(frame_bgr)
        output = self.backend.infer(input_data)

        top_idx = int(np.argmax(output))
        confidence = float(output[top_idx])
        class_name = self.class_names[top_idx] if top_idx < len(self.class_names) else f"class_{top_idx}"

        k = min(top_k, len(output))
        topk_idx = np.argsort(output)[-k:][::-1]
        topk = [(self.class_names[i] if i < len(self.class_names) else f"class_{i}", float(output[i])) for i in topk_idx]

        return {
            "class_name": class_name,
            "confidence": confidence,
            "topk": topk,
        }


def run_one_image(classifier: GrainClassifier, image_path: str, top_k: int):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Could not read image: {image_path}")
        return

    result = classifier.predict(frame, top_k=top_k)

    print(f"\n{'='*60}")
    print(f"Image: {image_path}")
    print(f"Image size (as loaded): {frame.shape[1]}x{frame.shape[0]}")
    print(f"{'-'*60}")
    print(f"TOP PREDICTION: {result['class_name']}   ({result['confidence']*100:.2f}%)")
    print(f"{'-'*60}")
    print(f"Top-{top_k} breakdown:")
    for rank, (name, conf) in enumerate(result["topk"], start=1):
        print(f"  {rank}. {name:<15} {conf*100:6.2f}%")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="GrainSense Stage 1 - Static image prediction test")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to .keras, .pth, .pt, or .tflite model file")
    parser.add_argument("--classes", default=CLASSES_PATH, help="Path to class_names.txt")
    parser.add_argument("--image", default=IMAGE_PATH, help="Path to a single image to test")
    parser.add_argument("--folder", default=FOLDER_PATH, help="Path to a folder of images to test (batch mode)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to show (default 5)")
    parser.add_argument("--arch", default="efficientnet-b3", help="PyTorch model architecture (only used for .pth/.pt models)")
    parser.add_argument("--img-size", type=int, default=None, help="Override model input size")
    args = parser.parse_args()

    if not args.image and not args.folder:
        print("ERROR: Provide either --image <path> or --folder <path> "
              "(or set IMAGE_PATH / FOLDER_PATH in the CONFIG block).")
        sys.exit(1)

    classifier = GrainClassifier(args.model, args.classes, args)

    if args.image:
        run_one_image(classifier, args.image, args.top_k)

    if args.folder:
        folder = Path(args.folder)
        if not folder.is_dir():
            print(f"ERROR: Not a folder: {args.folder}")
            sys.exit(1)
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])
        if not images:
            print(f"No images found in {args.folder}")
            sys.exit(1)
        print(f"\n[INFO] Running batch test on {len(images)} images...\n")
        for img_path in images:
            run_one_image(classifier, str(img_path), args.top_k)


if __name__ == "__main__":
    main()
