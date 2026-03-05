import cv2
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt

def add_noise_and_apply_rank_filter():
    """
    Add salt & pepper and Gaussian noise to image, then remove with rank filter
    """
    # Create a test image with varying intensities
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # Create gradient patterns
    for i in range(300):
        for j in range(300):
            img[i, j] = int((i + j) / 2.35)  # Gradient
    
    # Add shapes
    cv2.rectangle(img, (50, 50), (250, 250), 200, 3)
    cv2.circle(img, (150, 150), 80, 100, -1)
    
    # Add salt and pepper noise
    def add_salt_pepper_noise(image, prob=0.08):
        noisy = image.copy()
        h, w = image.shape
        
        # Randomly add salt and pepper
        random_mask = np.random.random((h, w))
        noisy[random_mask < prob/2] = 0
        noisy[random_mask > 1 - prob/2] = 255
        
        return noisy
    
    # Add Gaussian noise
    def add_gaussian_noise(image, mean=0, sigma=20):
        gauss = np.random.normal(mean, sigma, image.shape)
        noisy = image + gauss
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy
    
    # Apply rank filter (percentile filter)
    def rank_filter(image, kernel_size=3, percentile=50):
        # Create footprint
        footprint = np.ones((kernel_size, kernel_size))
        # Apply percentile filter
        filtered = ndimage.percentile_filter(image, percentile, footprint=footprint)
        return filtered.astype(np.uint8)
    
    # Add noises
    img_sp = add_salt_pepper_noise(img, prob=0.08)
    img_gaussian = add_gaussian_noise(img, sigma=20)
    
    # Apply rank filter with different percentiles
    percentiles = [10, 25, 50, 75, 90]
    sp_results = []
    gaussian_results = []
    
    for p in percentiles:
        sp_results.append(rank_filter(img_sp, kernel_size=3, percentile=p))
        gaussian_results.append(rank_filter(img_gaussian, kernel_size=3, percentile=p))
    
    # Display results - FIXED SUBPLOT LAYOUT
    plt.figure(figsize=(18, 12))
    
    # Row 1: Original and noisy images
    plt.subplot(3, 4, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(3, 4, 2)
    plt.imshow(img_sp, cmap='gray')
    plt.title('Salt & Pepper Noise')
    plt.axis('off')
    
    plt.subplot(3, 4, 3)
    plt.imshow(img_gaussian, cmap='gray')
    plt.title('Gaussian Noise')
    plt.axis('off')
    
    plt.subplot(3, 4, 4)
    plt.text(0.1, 0.5, 'Noise Added\nImages', fontsize=14, ha='center')
    plt.axis('off')
    
    # Row 2: Rank filter results for S&P noise (first 4 percentiles)
    for idx in range(4):
        plt.subplot(3, 4, idx+5)
        plt.imshow(sp_results[idx], cmap='gray')
        plt.title(f'Rank {percentiles[idx]}% (S&P)')
        plt.axis('off')
    
    # Row 3: Last percentile for S&P and first 3 for Gaussian
    plt.subplot(3, 4, 9)
    plt.imshow(sp_results[4], cmap='gray')
    plt.title(f'Rank {percentiles[4]}% (S&P)')
    plt.axis('off')
    
    for idx in range(3):
        plt.subplot(3, 4, idx+10)
        plt.imshow(gaussian_results[idx], cmap='gray')
        plt.title(f'Rank {percentiles[idx]}% (Gaussian)')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Second figure for remaining Gaussian results
    plt.figure(figsize=(12, 8))
    
    for idx in range(2):
        plt.subplot(1, 2, idx+1)
        plt.imshow(gaussian_results[idx+3], cmap='gray')
        plt.title(f'Rank {percentiles[idx+3]}% (Gaussian)')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Quality comparison plot
    plt.figure(figsize=(12, 5))
    
    psnr_sp = [cv2.PSNR(img, result) for result in sp_results]
    psnr_gaussian = [cv2.PSNR(img, result) for result in gaussian_results]
    
    plt.subplot(1, 2, 1)
    plt.plot(percentiles, psnr_sp, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Percentile')
    plt.ylabel('PSNR (dB)')
    plt.title('Rank Filter Performance - S&P Noise')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(percentiles, psnr_gaussian, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('Percentile')
    plt.ylabel('PSNR (dB)')
    plt.title('Rank Filter Performance - Gaussian Noise')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Save results
    cv2.imwrite('output_7_original.jpg', img)
    cv2.imwrite('output_7_sp_noise.jpg', img_sp)
    cv2.imwrite('output_7_gaussian_noise.jpg', img_gaussian)
    
    for idx, (p, result) in enumerate(zip(percentiles, sp_results)):
        cv2.imwrite(f'output_7_sp_rank_{p}.jpg', result)
    
    for idx, (p, result) in enumerate(zip(percentiles, gaussian_results)):
        cv2.imwrite(f'output_7_gaussian_rank_{p}.jpg', result)
    
    print("Images saved successfully!")
    print("\nBest percentile for S&P noise:", percentiles[np.argmax(psnr_sp)])
    print("Best percentile for Gaussian noise:", percentiles[np.argmax(psnr_gaussian)])
    
    return sp_results[2], gaussian_results[2]  # Return median filter results

# Run the function
if __name__ == "__main__":
    add_noise_and_apply_rank_filter()