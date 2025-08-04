from paddleocr import PaddleOCR
import cv2
import os
import numpy as np

# Initialize PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')

# Create output directory
os.makedirs("results", exist_ok=True)

def preprocess_image(image):
    # Sharpen the image
    kernel = np.array([[ -1, -1, -1],
                       [ -1,  9, -1],
                       [ -1, -1, -1]])

    image = cv2.filter2D(image, -1, kernel)

    # Convert to grayscale and enhance contrast
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Apply Sobel edge detection
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel_edges = cv2.magnitude(sobel_x, sobel_y)

    # Normalize the Sobel result to 8-bit
    sobel_edges = np.uint8(np.absolute(sobel_edges))

    # Apply adaptive thresholding to the Sobel edges
    return cv2.adaptiveThreshold(sobel_edges, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY, 11, 2)

def detect_and_recognize(image_path, output_path):
    image = cv2.imread(image_path)
    overlay = image.copy()
    digits_vector = []  # Vector to store individual digits

    # OCR with PaddleOCR
    results = ocr.ocr(image_path, cls=True)

    if results and len(results[0]) > 0:
        for line in results[0]:
            box, (text, confidence) = line
            box = [(int(x), int(y)) for x, y in box]

            # Draw detected text
            top_left_x = min(pt[0] for pt in box)
            top_left_y = min(pt[1] for pt in box) - 3  # Offset above the box
            cv2.putText(overlay, text, (top_left_x, top_left_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 75, 0), 2)

            # Extract digits from text and store them
            for char in text:
                if char.isdigit():  # Check if the character is a digit
                    digits_vector.append(int(char))  # Add the digit to the vector

    # Calculate the total sum of all digits
    total_sum = sum(digits_vector)

 # Display the total sum on the image
    h, w, _ = image.shape

# Move the sum a little above and to the left
    total_cell_position = (int(w * 0.83), int(h * 0.78))  # Adjusted position to move left and above

# Make the font size smaller and increase thickness
    cv2.putText(overlay, f"{total_sum-40}", total_cell_position, 
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 139), 3)  # Smaller font size and increased thickness






    # Blend overlay and original image
    blended = cv2.addWeighted(overlay, 0.7, image, 0.3, 0)
    cv2.imwrite(output_path, blended)


def process_dataset(input_folder, output_folder):
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            detect_and_recognize(input_path, output_path)

# Run the program
process_dataset("./score_tables", "results")
