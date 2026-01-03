import numpy as np
from PIL import Image
from skimage import color


def preprocess_image(image_path):
    img = Image.open(image_path)
    img = img.crop((80, 80, 450, 400))
    gray = color.rgb2gray(np.array(img))
    return gray
