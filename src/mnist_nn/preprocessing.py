import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image) -> np.ndarray:
    # 1. Convert to grayscale
    image = image.convert("L")

    # 2. Find the digit's bounding box
    image_array = np.array(image)
    mask = image_array > 20

    if not np.any(mask):
        raise ValueError("No digit detected in the image.")

    ys, xs = np.where(mask)

    left = int(xs.min())
    right = int(xs.max()) + 1
    top = int(ys.min())
    bottom = int(ys.max()) + 1

    cropped = image.crop((left, top, right, bottom))

    # 3. Resize while preserving aspect ratio
    width, height = cropped.size
    scale = 20 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = cropped.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # 4. Center on a 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas.paste(resized, (x_offset, y_offset))

    # 5. Normalize and flatten
    X = np.array(canvas, dtype=np.float32) / 255.0
    X = X.reshape(784, 1)

    return X
