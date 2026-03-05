import cv2
import numpy as np
import matplotlib.pyplot as plt

def color_to_grey_thresholding():
    """
    Convert color image to binary (grey) image using thresholding
    Creates a sample image if no image path is provided
    """
    # Create a sample color image
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    
    # Draw some shapes to make it interesting
    cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)  # Blue square
    cv2.circle(img, (200, 200), 50, (0, 255, 0), -1)  # Green circle
    cv2.rectangle(img, (100, 200), (250, 280), (0, 0, 255), -1)  # Red rectangle
    
    # Add some text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, 'IP Lab', (50, 250), font, 1, (255, 255, 255), 2)
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to grayscale first
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding (binary)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Display results
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img_rgb)
    plt.title('Original Color Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Grayscale Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(binary, cmap='gray')
    plt.title('Binary Image (Thresholding)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Save the results
    cv2.imwrite('output_1_original.jpg', img)
    cv2.imwrite('output_1_gray.jpg', gray)
    cv2.imwrite('output_1_binary.jpg', binary)
    print("Images saved: output_1_original.jpg, output_1_gray.jpg, output_1_binary.jpg")
    
    return binary

# Run the function
color_to_grey_thresholding()