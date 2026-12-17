import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve as np_convolve

# Generalized 2D Convolution Function
def manual_convolution(image, kernel, stride=1, padding="valid", mode="convolution"):
    """Performs manual 2D convolution or correlation on a grayscale image."""
    if padding == "same":
        pad_height = (kernel.shape[0] - 1) // 2
        pad_width = (kernel.shape[1] - 1) // 2
        image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode="constant")

    output_height = (image.shape[0] - kernel.shape[0]) // stride + 1
    output_width = (image.shape[1] - kernel.shape[1]) // stride + 1
    output = np.zeros((output_height, output_width))

    # Flip kernel for convolution mode
    if mode == "convolution":
        kernel = np.flip(kernel)

    for i in range(0, output_height):
        for j in range(0, output_width):
            region = image[i * stride:i * stride + kernel.shape[0], j * stride:j * stride + kernel.shape[1]]
            output[i, j] = np.sum(region * kernel)

    return output

# Load a grayscale image 
def load_grayscale_image():
    from skimage import data, color
    from skimage.transform import resize
    image = color.rgb2gray(data.astronaut())
    image = resize(image, (256, 256), anti_aliasing=True)
    return image

# Visualization of image and kernels
def visualize_results(original, results, titles):
    plt.figure(figsize=(15, 5))
    plt.subplot(1, len(results) + 1, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    for i, (result, title) in enumerate(zip(results, titles), 2):
        plt.subplot(1, len(results) + 1, i)
        plt.imshow(result, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.show()


if __name__ == "__main__":
    # Load grayscale image
    image = load_grayscale_image()

    # Define kernels
    edge_detection_kernel = np.array([[-1, -1, -1],
                                       [-1,  8, -1],
                                       [-1, -1, -1]])

    blur_kernel = np.array([[1, 1, 1],
                             [1, 1, 1],
                             [1, 1, 1]]) / 9

    sharpen_kernel = np.array([[0, -1, 0],
                                [-1,  5, -1],
                                [0, -1, 0]])

    symmetric_kernel = np.array([[0.25, 0.25],
                                  [0.25, 0.25]])

    non_symmetric_kernel = np.array([[ 1,  2,  1],
                                      [ 0,  0,  0],
                                      [-1, -2, -1]])

    # Perform manual convolution with different kernels
    edge_detection = manual_convolution(image, edge_detection_kernel, padding="same", mode="convolution")
    blur = manual_convolution(image, blur_kernel, padding="same", mode="convolution")
    sharpen = manual_convolution(image, sharpen_kernel, padding="same", mode="convolution")

    # Compare convolution vs correlation
    symmetric_conv = manual_convolution(image, symmetric_kernel, padding="same", mode="convolution")
    symmetric_corr = manual_convolution(image, symmetric_kernel, padding="same", mode="correlation")

    non_symmetric_conv = manual_convolution(image, non_symmetric_kernel, padding="same", mode="convolution")
    non_symmetric_corr = manual_convolution(image, non_symmetric_kernel, padding="same", mode="correlation")

    # Visualize results
    visualize_results(image, [edge_detection, blur, sharpen], ["Edge Detection", "Blur", "Sharpen"])
    visualize_results(image, [symmetric_conv, symmetric_corr], ["Symmetric Convolution", "Symmetric Correlation"])
    visualize_results(image, [non_symmetric_conv, non_symmetric_corr], ["Non-Symmetric Convolution", "Non-Symmetric Correlation"])

    # Analysis
    print("Edge Detection Kernel highlights edges by emphasizing intensity differences.")
    print("Blur Kernel smoothens the image by averaging neighboring pixels.")
    print("Sharpen Kernel enhances edges by emphasizing differences from neighbors.")
    print("Symmetric Kernels behave similarly for convolution and correlation.")
    print("Non-Symmetric Kernels (e.g., Sobel filters) are directional and highlight specific patterns differently in convolution vs. correlation.")
