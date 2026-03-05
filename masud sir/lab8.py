import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_noise_and_apply_gaussian_filter():
    """
    Add salt & pepper and Gaussian noise to image, then remove with Gaussian filter
    """
    # Create a test image with fine details
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # Create a checkerboard pattern
    for i in range(0, 300, 30):
        for j in range(0, 300, 30):
            if (i//30 + j//30) % 2 == 0:
                img[i:i+30, j:j+30] = 200
            else:
                img[i:i+30, j:j+30] = 50
    
    # Add circles
    cv2.circle(img, (150, 150), 100, 150, 2)
    cv2.circle(img, (150, 150), 50, 255, -1)
    
    # Add lines
    cv2.line(img, (0, 150), (300, 150), 100, 2)
    cv2.line(img, (150, 0), (150, 300), 100, 2)
    
    # Add salt and pepper noise
    def add_salt_pepper_noise(image, prob=0.05):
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
    def add_gaussian_noise(image, mean=0, sigma=15):
        gauss = np.random.normal(mean, sigma, image.shape)
        noisy = image + gauss
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy
    
    # Add noises
    img_sp = add_salt_pepper_noise(img, prob=0.05)
    img_gaussian = add_gaussian_noise(img, sigma=15)
    
    # Apply Gaussian filter with different parameters
    kernel_sizes = [(3, 3), (5, 5), (7, 7)]
    sigma_values = [0.5, 1.0, 2.0]
    
    sp_results = []
    gaussian_results = []
    
    # Test different kernel sizes (with automatic sigma)
    for ksize in kernel_sizes:
        sp_results.append(cv2.GaussianBlur(img_sp, ksize, 0))
        gaussian_results.append(cv2.GaussianBlur(img_gaussian, ksize, 0))
    
    # Display results
    plt.figure(figsize=(18, 12))
    
    # Original and noisy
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
    
    # Gaussian filter results for S&P noise (different kernel sizes)
    for idx, (ksize, result) in enumerate(zip(kernel_sizes, sp_results)):
        plt.subplot(3, 4, idx+4)
        plt.imshow(result, cmap='gray')
        plt.title(f'Gaussian {ksize[0]}x{ksize[1]} (S&P)')
        plt.axis('off')
    
    # Gaussian filter results for Gaussian noise (different kernel sizes)
    for idx, (ksize, result) in enumerate(zip(kernel_sizes, gaussian_results)):
        plt.subplot(3, 4, idx+7)
        plt.imshow(result, cmap='gray')
        plt.title(f'Gaussian {ksize[0]}x{ksize[1]} (Gaussian)')
        plt.axis('off')
    
    plt.subplot(3, 4, 10)
    # Compare with different sigma values for 5x5 kernel
    sigma_results = []
    for sigma in sigma_values:
        sigma_results.append(cv2.GaussianBlur(img_gaussian, (5, 5), sigma))
    
    # Plot sigma comparison
    for idx, (sigma, result) in enumerate(zip(sigma_values, sigma_results)):
        plt.plot(result[150, :], label=f'σ={sigma}')
    plt.title('Effect of Sigma (Gaussian noise)')
    plt.xlabel('Pixel position')
    plt.ylabel('Intensity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 3D visualization of filtering effect
    fig = plt.figure(figsize=(15, 5))
    
    ax1 = fig.add_subplot(131, projection='3d')
    X, Y = np.meshgrid(range(0, 300, 5), range(0, 300, 5))
    ax1.plot_surface(X, Y, img[::5, ::5], cmap='viridis')
    ax1.set_title('Original Surface')
    
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.plot_surface(X, Y, img_gaussian[::5, ::5], cmap='plasma')
    ax2.set_title('Noisy Surface')
    
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.plot_surface(X, Y, gaussian_results[1][::5, ::5], cmap='magma')
    ax3.set_title('Filtered Surface')
    
    plt.tight_layout()
    plt.show()
    
    # Save results
    cv2.imwrite('output_8_original.jpg', img)
    cv2.imwrite('output_8_sp_noise.jpg', img_sp)
    cv2.imwrite('output_8_gaussian_noise.jpg', img_gaussian)
    
    for idx, ksize in enumerate(kernel_sizes):
        cv2.imwrite(f'output_8_sp_gaussian_{ksize[0]}x{ksize[1]}.jpg', sp_results[idx])
        cv2.imwrite(f'output_8_gaussian_gaussian_{ksize[0]}x{ksize[1]}.jpg', gaussian_results[idx])
    
    print("Images saved successfully!")
    
    # Print PSNR values
    print("\nPSNR Values for Different Kernel Sizes:")
    for idx, ksize in enumerate(kernel_sizes):
        print(f"S&P Noise - {ksize[0]}x{ksize[1]}: {cv2.PSNR(img, sp_results[idx]):.2f} dB")
    for idx, ksize in enumerate(kernel_sizes):
        print(f"Gaussian Noise - {ksize[0]}x{ksize[1]}: {cv2.PSNR(img, gaussian_results[idx]):.2f} dB")
    
    return sp_results[1], gaussian_results[1]  # Return 5x5 results

# Run the function
add_noise_and_apply_gaussian_filter()