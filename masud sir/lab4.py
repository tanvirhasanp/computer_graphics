import cv2
import numpy as np
import matplotlib.pyplot as plt

def histogram_two_peaks():
    """
    Create and analyze histogram with two distinctive peaks
    """
    # Create a synthetic bimodal image
    img = np.zeros((400, 400), dtype=np.uint8)
    
    # Background (dark) - Gaussian distribution
    background = np.random.normal(50, 15, (400, 400)).astype(np.uint8)
    
    # Foreground (bright) - Gaussian distribution
    foreground = np.random.normal(200, 20, (400, 400)).astype(np.uint8)
    
    # Create a mask for foreground (circle in the middle)
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 150, 255, -1)
    
    # Combine background and foreground
    img = background.copy()
    img[mask == 255] = foreground[mask == 255]
    
    # Calculate histogram
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    
    # Find peaks using peak detection
    def find_peaks(hist_data, threshold=0.3):
        peaks = []
        for i in range(1, len(hist_data) - 1):
            if (hist_data[i] > hist_data[i-1] and 
                hist_data[i] > hist_data[i+1] and 
                hist_data[i] > threshold * np.max(hist_data)):
                peaks.append(i)
        return peaks
    
    peaks = find_peaks(hist.flatten())
    
    # Apply Otsu's thresholding
    _, otsu_threshold = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Display results
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Bimodal Image (Background + Foreground)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.plot(hist, color='blue', linewidth=2)
    plt.title('Histogram with Two Distinct Peaks')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Mark peaks
    for i, peak in enumerate(peaks[:2]):
        plt.axvline(x=peak, color='red', linestyle='--', linewidth=2, alpha=0.7)
        plt.text(peak, hist[peak], f'Peak {i+1}: {peak}', 
                rotation=0, verticalalignment='bottom', fontsize=10)
    
    plt.subplot(2, 3, 3)
    plt.imshow(otsu_threshold, cmap='gray')
    plt.title(f'Otsu Thresholding\nThreshold = {otsu_threshold[0,0]}')
    plt.axis('off')
    
    # Create 3D visualization of the image
    from mpl_toolkits.mplot3d import Axes3D
    
    ax = plt.subplot(2, 3, 4, projection='3d')
    X, Y = np.meshgrid(range(0, 400, 10), range(0, 400, 10))
    Z = img[::10, ::10]
    ax.plot_surface(X, Y, Z, cmap='viridis')
    ax.set_title('3D Surface Plot')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Intensity')
    
    plt.subplot(2, 3, 5)
    # Separate histogram by color
    plt.hist(img[img < 128].ravel(), bins=64, alpha=0.7, label='Background', color='blue')
    plt.hist(img[img >= 128].ravel(), bins=64, alpha=0.7, label='Foreground', color='red')
    plt.title('Separated Histograms')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.legend()
    
    plt.subplot(2, 3, 6)
    # Cumulative histogram
    cumulative = np.cumsum(hist) / np.sum(hist)
    plt.plot(cumulative, color='green', linewidth=2)
    plt.title('Cumulative Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Cumulative Frequency')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # Save results
    cv2.imwrite('output_4_bimodal.jpg', img)
    cv2.imwrite('output_4_otsu.jpg', otsu_threshold)
    print("Images saved: output_4_bimodal.jpg, output_4_otsu.jpg")
    print(f"Detected peaks at intensities: {peaks[:2]}")
    
    return peaks

# Run the function
histogram_two_peaks()