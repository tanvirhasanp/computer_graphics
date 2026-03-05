import cv2
import numpy as np
import matplotlib.pyplot as plt

def exponential_transformation():
    """
    Apply exponential (gamma) transformation
    Creates a sample image and applies different gamma values
    """
    # Create a sample image
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # Create radial gradient
    center = (150, 150)
    for i in range(300):
        for j in range(300):
            dist = np.sqrt((i - center[0])**2 + (j - center[1])**2)
            img[i, j] = int(min(255, dist * 1.5))
    
    # Apply gamma correction with different values
    gamma_values = [0.3, 0.5, 1.0, 2.0, 3.0]
    results = []
    
    plt.figure(figsize=(15, 10))
    
    for idx, gamma in enumerate(gamma_values):
        # Normalize pixel values to [0, 1]
        img_normalized = img / 255.0
        
        # Apply gamma correction
        gamma_corrected = np.power(img_normalized, gamma)
        
        # Scale back to [0, 255]
        gamma_corrected = (gamma_corrected * 255).astype(np.uint8)
        results.append(gamma_corrected)
        
        plt.subplot(2, 3, idx+1)
        plt.imshow(gamma_corrected, cmap='gray')
        plt.title(f'Gamma = {gamma}')
        plt.axis('off')
        
        # Save each result
        cv2.imwrite(f'output_3_gamma_{gamma}.jpg', gamma_corrected)
    
    plt.subplot(2, 3, 6)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    cv2.imwrite('output_3_original.jpg', img)
    
    plt.tight_layout()
    plt.show()
    
    # Plot comparison
    plt.figure(figsize=(12, 4))
    for idx, gamma in enumerate(gamma_values):
        plt.plot(results[idx].ravel()[:1000:10], label=f'γ={gamma}')
    plt.title('Intensity Profiles for Different Gamma Values')
    plt.xlabel('Pixel Position')
    plt.ylabel('Intensity')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    print("Images saved for gamma values:", gamma_values)
    
    return results

# Run the function
exponential_transformation()