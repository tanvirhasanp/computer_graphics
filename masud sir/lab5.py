import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_noise_and_apply_mean_filter():
    """
    Add salt & pepper and Gaussian noise to image, then remove with mean filter
    """
    # Create a clean test image
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # Create patterns
    cv2.rectangle(img, (50, 50), (250, 250), 255, 2)  # Square border
    cv2.circle(img, (150, 150), 80, 200, -1)  # Circle
    cv2.line(img, (50, 50), (250, 250), 150, 3)  # Diagonal line
    cv2.line(img, (250, 50), (50, 250), 100, 3)  # Other diagonal
    
    # Add some text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, 'MEAN FILTER', (50, 280), font, 0.7, 255, 2)
    
    # Add salt and pepper noise
    def add_salt_pepper_noise(image, prob=0.05):
        noisy = image.copy()
        h, w = image.shape
        num_pixels = h * w
        
        # Add salt noise (white)
        num_salt = int(num_pixels * prob / 2)
        salt_coords = [np.random.randint(0, i, num_salt) for i in image.shape]
        noisy[salt_coords[0], salt_coords[1]] = 255
        
        # Add pepper noise (black)
        num_pepper = int(num_pixels * prob / 2)
        pepper_coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
        noisy[pepper_coords[0], pepper_coords[1]] = 0
        
        return noisy
    
    # Add Gaussian noise
    def add_gaussian_noise(image, mean=0, sigma=25):
        gauss = np.random.normal(mean, sigma, image.shape)
        noisy = image + gauss
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy
    
    # Apply mean filter
    def mean_filter(image, kernel_size=3):
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        filtered = cv2.filter2D(image, -1, kernel)
        return filtered
    
    # Add noises
    img_sp = add_salt_pepper_noise(img, prob=0.08)
    img_gaussian = add_gaussian_noise(img, sigma=30)
    
    # Apply mean filter with different kernel sizes
    img_sp_filtered_3 = mean_filter(img_sp, kernel_size=3)
    img_sp_filtered_5 = mean_filter(img_sp, kernel_size=5)
    img_gaussian_filtered_3 = mean_filter(img_gaussian, kernel_size=3)
    img_gaussian_filtered_5 = mean_filter(img_gaussian, kernel_size=5)
    
    # Display results
    plt.figure(figsize=(15, 12))
    
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(3, 3, 2)
    plt.imshow(img_sp, cmap='gray')
    plt.title('Salt & Pepper Noise')
    plt.axis('off')
    
    plt.subplot(3, 3, 3)
    plt.imshow(img_sp_filtered_3, cmap='gray')
    plt.title('Mean Filter 3x3 (S&P)')
    plt.axis('off')
    
    plt.subplot(3, 3, 4)
    plt.imshow(img_sp_filtered_5, cmap='gray')
    plt.title('Mean Filter 5x5 (S&P)')
    plt.axis('off')
    
    plt.subplot(3, 3, 5)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(3, 3, 6)
    plt.imshow(img_gaussian, cmap='gray')
    plt.title('Gaussian Noise')
    plt.axis('off')
    
    plt.subplot(3, 3, 7)
    plt.imshow(img_gaussian_filtered_3, cmap='gray')
    plt.title('Mean Filter 3x3 (Gaussian)')
    plt.axis('off')
    
    plt.subplot(3, 3, 8)
    plt.imshow(img_gaussian_filtered_5, cmap='gray')
    plt.title('Mean Filter 5x5 (Gaussian)')
    plt.axis('off')
    
    plt.subplot(3, 3, 9)
    # Calculate and show PSNR values
    psnr_sp_3 = cv2.PSNR(img, img_sp_filtered_3)
    psnr_sp_5 = cv2.PSNR(img, img_sp_filtered_5)
    psnr_gauss_3 = cv2.PSNR(img, img_gaussian_filtered_3)
    psnr_gauss_5 = cv2.PSNR(img, img_gaussian_filtered_5)
    
    plt.text(0.1, 0.9, f'PSNR Values:', fontsize=12, fontweight='bold')
    plt.text(0.1, 0.7, f'S&P 3x3: {psnr_sp_3:.2f} dB', fontsize=10)
    plt.text(0.1, 0.5, f'S&P 5x5: {psnr_sp_5:.2f} dB', fontsize=10)
    plt.text(0.1, 0.3, f'Gaussian 3x3: {psnr_gauss_3:.2f} dB', fontsize=10)
    plt.text(0.1, 0.1, f'Gaussian 5x5: {psnr_gauss_5:.2f} dB', fontsize=10)
    plt.axis('off')
    plt.title('Quality Metrics')
    
    plt.tight_layout()
    plt.show()
    
    # Save results
    cv2.imwrite('output_5_original.jpg', img)
    cv2.imwrite('output_5_sp_noise.jpg', img_sp)
    cv2.imwrite('output_5_gaussian_noise.jpg', img_gaussian)
    cv2.imwrite('output_5_sp_filtered_3.jpg', img_sp_filtered_3)
    cv2.imwrite('output_5_sp_filtered_5.jpg', img_sp_filtered_5)
    cv2.imwrite('output_5_gaussian_filtered_3.jpg', img_gaussian_filtered_3)
    cv2.imwrite('output_5_gaussian_filtered_5.jpg', img_gaussian_filtered_5)
    print("Images saved successfully!")
    
    return img_sp_filtered_3, img_gaussian_filtered_3

# Run the function
add_noise_and_apply_mean_filter()