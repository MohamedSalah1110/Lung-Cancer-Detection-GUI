import numpy as np
import scipy.ndimage as ndimage
from skimage import measure, segmentation


def generate_markers(image):
    marker_internal = image < 0.6
    marker_internal = segmentation.clear_border(marker_internal)

    labels = measure.label(marker_internal)
    areas = sorted([r.area for r in measure.regionprops(labels)])

    if len(areas) > 2:
        for region in measure.regionprops(labels):
            if region.area < areas[-2]:
                for coord in region.coords:
                    labels[coord[0], coord[1]] = 0

    marker_internal = labels > 0

    external_a = ndimage.binary_dilation(marker_internal, iterations=10)
    external_b = ndimage.binary_dilation(marker_internal, iterations=55)
    marker_external = external_b ^ external_a

    segmented_image = np.where(marker_internal, image, np.ones_like(image))

    return segmented_image
