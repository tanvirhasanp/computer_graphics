import cv2
import numpy as np
import matplotlib.pyplot as plt

def logarithmic_transformation():
    """
    Apply logarithmic transformation to enhance dark regions
    Creates a sample low-contrast image
    """
    # Create a sample low-contrast image
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # Create gradient
    for i in range(300):
        for j in range(300):
            img[i, j] = int(50 + (i * j) / 900)  # Low contrast range
    
    # Add some shapes with low contrast
    cv2.circle(img, (150, 150), 50, 100, -1)
    cv2.rectangle(img, (50, 50), (100, 100), 150, -1)
    
    # Apply logarithmic transformation
    c = 255 / np.log(1 + np.max(img))
    log_transformed = c * np.log(1 + img.astype(np.float64))
    log_transformed = np.array(log_transformed, dtype=np.uint8)
    
    # Display results
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Low Contrast Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(log_transformed, cmap='gray')
    plt.title('Log Transformed (Enhanced)')
    plt.axis('off')
    
    # Plot histograms
    plt.subplot(1, 3, 3)
    plt.hist(img.ravel(), bins=256, alpha=0.5, label='Original', color='blue')
    plt.hist(log_transformed.ravel(), bins=256, alpha=0.5, label='Log Transformed', color='red')
    plt.title('Histogram Comparison')
    plt.legend()
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    
    plt.tight_layout()
    plt.show()
    
    # Save results
    cv2.imwrite('output_2_original.jpg', img)
    cv2.imwrite('output_2_log_transformed.jpg', log_transformed)
    print("Images saved: output_2_original.jpg, output_2_log_transformed.jpg")
    
    return log_transformed

# Run the function
logarithmic_transformation()