import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_noise_and_apply_median_filter():
    """
    Add salt & pepper and Gaussian noise to image, then remove with median filter
    """
    # Create a clean test image with fine details
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # Create patterns with fine details
    for i in range(0, 300, 20):
        cv2.line(img, (i, 0), (i, 300), 200, 1)
        cv2.line(img, (0, i), (300, i), 150, 1)
    
    cv2.circle(img, (150, 150), 100, 255, 2)
    cv2.circle(img, (150, 150), 50, 255, -1)
    
    # Add some text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, 'MEDIAN', (90, 160), font, 1, 255, 2)
    cv2.putText(img, 'FILTER', (100, 200), font, 1, 255, 2)
    
    # Add salt and pepper noise
    def add_salt_pepper_noise(image, prob=0.1):
        noisy = image.copy()
        h, w = image.shape
        
        # Salt noise
        salt_mask = np.random.random((h, w)) < prob/2
        noisy[salt_mask] = 255
        
        # Pepper noise
        pepper_mask = np.random.random((h, w)) < prob/2
        noisy[pepper_mask] = 0
        
        return noisy
    
    # Add Gaussian noise
    def add_gaussian_noise(image, mean=0, sigma=20):
        gauss = np.random.normal(mean, sigma, image.shape)
        noisy = image + gauss
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy
    
    # Add noises
    img_sp = add_salt_pepper_noise(img, prob=0.1)
    img_gaussian = add_gaussian_noise(img, sigma=20)
    
    # Apply median filter with different kernel sizes
    img_sp_filtered_3 = cv2.medianBlur(img_sp, 3)
    img_sp_filtered_5 = cv2.medianBlur(img_sp, 5)
    img_gaussian_filtered_3 = cv2.medianBlur(img_gaussian, 3)
    img_gaussian_filtered_5 = cv2.medianBlur(img_gaussian, 5)
    
    # Display results
    plt.figure(figsize=(15, 12))
    
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(3, 3, 2)
    plt.imshow(img_sp, cmap='gray')
    plt.title('Salt & Pepper Noise (10%)')
    plt.axis('off')
    
    plt.subplot(3, 3, 3)
    plt.imshow(img_sp_filtered_3, cmap='gray')
    plt.title('Median Filter 3x3 (S&P)')
    plt.axis('off')
    
    plt.subplot(3, 3, 4)
    plt.imshow(img_sp_filtered_5, cmap='gray')
    plt.title('Median Filter 5x5 (S&P)')
    plt.axis('off')
    
    plt.subplot(3, 3, 5)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(3, 3, 6)
    plt.imshow(img_gaussian, cmap='gray')
    plt.title('Gaussian Noise (σ=20)')
    plt.axis('off')
    
    plt.subplot(3, 3, 7)
    plt.imshow(img_gaussian_filtered_3, cmap='gray')
    plt.title('Median Filter 3x3 (Gaussian)')
    plt.axis('off')
    
    plt.subplot(3, 3, 8)
    plt.imshow(img_gaussian_filtered_5, cmap='gray')
    plt.title('Median Filter 5x5 (Gaussian)')
    plt.axis('off')
    
    plt.subplot(3, 3, 9)
    # Show difference images
    diff_sp = cv2.absdiff(img, img_sp_filtered_3)
    diff_gauss = cv2.absdiff(img, img_gaussian_filtered_3)
    
    plt.imshow(diff_sp, cmap='hot')
    plt.title('Difference Map (S&P)')
    plt.colorbar()
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Save results
    cv2.imwrite('output_6_original.jpg', img)
    cv2.imwrite('output_6_sp_noise.jpg', img_sp)
    cv2.imwrite('output_6_gaussian_noise.jpg', img_gaussian)
    cv2.imwrite('output_6_sp_median_3.jpg', img_sp_filtered_3)
    cv2.imwrite('output_6_sp_median_5.jpg', img_sp_filtered_5)
    cv2.imwrite('output_6_gaussian_median_3.jpg', img_gaussian_filtered_3)
    cv2.imwrite('output_6_gaussian_median_5.jpg', img_gaussian_filtered_5)
    print("Images saved successfully!")
    
    # Calculate and print metrics
    print(f"\nPSNR Values:")
    print(f"S&P Noise (3x3 median): {cv2.PSNR(img, img_sp_filtered_3):.2f} dB")
    print(f"S&P Noise (5x5 median): {cv2.PSNR(img, img_sp_filtered_5):.2f} dB")
    print(f"Gaussian Noise (3x3 median): {cv2.PSNR(img, img_gaussian_filtered_3):.2f} dB")
    print(f"Gaussian Noise (5x5 median): {cv2.PSNR(img, img_gaussian_filtered_5):.2f} dB")
    
    return img_sp_filtered_3, img_gaussian_filtered_3

# Run the function
add_noise_and_apply_median_filter()