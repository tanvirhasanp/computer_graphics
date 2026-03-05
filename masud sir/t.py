import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "input.jpg"

# Read image
img = cv2.imread(image_path)

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply threshold
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Show images
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.title("Grayscale")
plt.imshow(gray, cmap='gray')

plt.subplot(1,2,2)
plt.title("Threshold Image")
plt.imshow(thresh, cmap='gray')

plt.show()