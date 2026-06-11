import numpy as np
import matplotlib.pyplot as plt

# ====================== Common Kernels ======================
kernels = {
    "Identity": np.array([[0, 0, 0],
                          [0, 1, 0],
                          [0, 0, 0]]),
    
    "Edge_Laplacian": np.array([[ 0, -1,  0],
                                [-1,  4, -1],
                                [ 0, -1,  0]]),
    
    "Sobel_Horizontal": np.array([[-1, 0, 1],
                                  [-2, 0, 2],
                                  [-1, 0, 1]]),
    
    "Sobel_Vertical": np.array([[-1,-2,-1],
                                [ 0, 0, 0],
                                [ 1, 2, 1]]),
    
    "Sharpen": np.array([[ 0, -1,  0],
                         [-1,  5, -1],
                         [ 0, -1,  0]]),
    
    "Gaussian_Blur": np.array([[1, 2, 1],
                               [2, 4, 2],
                               [1, 2, 1]]) / 16.0,
    
    "Emboss": np.array([[-2, -1, 0],
                        [-1,  1, 1],
                        [ 0,  1, 2]])
}

# ====================== YOUR IMPLEMENTATIONS ======================

def convolve2d(image, kernel, stride=1, padding=0):
    """
    Perform 2D convolution (forward pass).
    
    Parameters:
        image: 2D numpy array (H, W) or 3D (H, W, C)
        kernel: 2D or 3D kernel
        stride, padding
    
    Returns: convolved output
    """
    # Handle 3D image (H, W, C)
    if len(image.shape) == 3:
        # Apply 2D convolution to each channel separately
        channels = []
        for c in range(image.shape[2]):
            channels.append(convolve2d(image[:, :, c], kernel, stride, padding))
        return np.stack(channels, axis=2)
    
    # Handle 3D kernel (H, W, out_channels)
    if len(kernel.shape) == 3:
        # Apply each output channel kernel separately
        outputs = []
        for c in range(kernel.shape[2]):
            outputs.append(convolve2d(image, kernel[:, :, c], stride, padding))
        return np.stack(outputs, axis=2)
    
    # 2D convolution for grayscale images
    H, W = image.shape
    kH, kW = kernel.shape
    
    # Add padding
    if padding > 0:
        padded = np.pad(image, padding, mode='constant')
    else:
        padded = image
    
    pH, pW = padded.shape
    
    # Calculate output dimensions
    out_H = (pH - kH) // stride + 1
    out_W = (pW - kW) // stride + 1
    
    # Initialize output
    output = np.zeros((out_H, out_W))
    
    # Perform convolution
    for i in range(out_H):
        for j in range(out_W):
            # Extract window
            window = padded[i*stride:i*stride+kH, j*stride:j*stride+kW]
            # Compute dot product
            output[i, j] = np.sum(window * kernel)
    
    return output


def max_pool2d(image, pool_size=2, stride=2):
    """Implement 2D max pooling"""
    # Handle 3D image (H, W, C)
    if len(image.shape) == 3:
        channels = []
        for c in range(image.shape[2]):
            channels.append(max_pool2d(image[:, :, c], pool_size, stride))
        return np.stack(channels, axis=2)
    
    H, W = image.shape
    out_H = (H - pool_size) // stride + 1
    out_W = (W - pool_size) // stride + 1
    
    output = np.zeros((out_H, out_W))
    
    for i in range(out_H):
        for j in range(out_W):
            window = image[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size]
            output[i, j] = np.max(window)
    
    return output


def avg_pool2d(image, pool_size=2, stride=2):
    """Implement 2D average pooling"""
    # Handle 3D image (H, W, C)
    if len(image.shape) == 3:
        channels = []
        for c in range(image.shape[2]):
            channels.append(avg_pool2d(image[:, :, c], pool_size, stride))
        return np.stack(channels, axis=2)
    
    H, W = image.shape
    out_H = (H - pool_size) // stride + 1
    out_W = (W - pool_size) // stride + 1
    
    output = np.zeros((out_H, out_W))
    
    for i in range(out_H):
        for j in range(out_W):
            window = image[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size]
            output[i, j] = np.mean(window)
    
    return output
