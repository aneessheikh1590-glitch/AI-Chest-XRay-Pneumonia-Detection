"""Code shared by the Colab notebook and the Streamlit app.

Keeping preprocessing and Grad-CAM in one place guarantees that training,
evaluation and inference behave the same way.
"""
import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]   # index 0 and index 1
THRESHOLD = 0.5
LAST_CONV_LAYER = "out_relu"            # last activation of MobileNetV2 (7x7x1280)


def load_image(source):
    """Open a file path or uploaded file as an RGB PIL image."""
    image = Image.open(source)
    image = ImageOps.exif_transpose(image)   # respect camera rotation tags
    return image.convert("RGB")


def preprocess(image):
    """Resize to 224x224 and return float32 pixels in [0, 255].

    Scaling to [-1, 1] happens inside the model, so it is applied exactly once.
    """
    resized = image.resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def build_model(weights="imagenet"):
    """MobileNetV2 + pooling + dropout + one sigmoid unit, built as a flat graph."""
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,), name="image")
    # Same maths as mobilenet_v2.preprocess_input: x / 127.5 - 1
    scaled = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="scale")(inputs)
    # input_tensor keeps every MobileNetV2 layer (incl. out_relu) directly accessible
    base = tf.keras.applications.MobileNetV2(
        input_tensor=scaled, include_top=False, weights=weights)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="head")(x)
    return tf.keras.Model(inputs, outputs, name="pneumonia_mobilenetv2")


def predict(model, array):
    """Return (class index, confidence, pneumonia probability) for one image."""
    probability = float(model(array[None], training=False).numpy()[0, 0])
    index = int(probability >= THRESHOLD)
    confidence = probability if index == 1 else 1.0 - probability
    return index, confidence, probability


def grad_cam(model, array):
    """Heatmap (7x7, values 0-1) for the predicted class.

    The gradient is taken from the logit z (the value before the sigmoid), so it
    does not vanish when the model is very confident.
    """
    conv_model = tf.keras.Model(model.inputs[0], model.get_layer(LAST_CONV_LAYER).output)
    kernel, bias = model.get_layer("head").get_weights()
    batch = tf.convert_to_tensor(array[None], dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv = conv_model(batch, training=False)
        tape.watch(conv)
        pooled = tf.reduce_mean(conv, axis=(1, 2))
        logit = tf.matmul(pooled, kernel) + bias
        predicted_pneumonia = float(tf.sigmoid(logit)[0, 0]) >= THRESHOLD
        score = logit if predicted_pneumonia else -logit

    gradients = tape.gradient(score, conv)
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(conv * channel_weights, axis=-1))[0].numpy()
    peak = cam.max()
    return cam / peak if peak > 0 else cam   # avoid dividing by zero


def overlay_heatmap(image, cam, alpha=0.4):
    """Resize the heatmap to the original image size and blend the two."""
    small = Image.fromarray(np.uint8(cam * 255))
    heat = np.asarray(small.resize(image.size, Image.BILINEAR)) / 255.0
    colored = colormaps["jet"](heat)[..., :3] * 255
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended, 0, 255)))
