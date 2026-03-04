import cv2
import pytesseract
import os
from matplotlib import pyplot as plt

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def run_tesseract_logistics(image_name):
    if not os.path.exists(image_name):
        print(f"File {image_name} not found.")
        return


    img = cv2.imread(image_name)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)

    custom_config = r'--oem 3 --psm 6'
    print(f"--- Tesseract Scanning: {image_name} ---")
    
    data = pytesseract.image_to_data(thresh, config=custom_config, output_type=pytesseract.Output.DICT)
    
    for i in range(len(data['text'])):
        if int(data['conf'][i]) > 20: 
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            text = data['text'][i].strip()
            
            if text:
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(img, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    plt.figure(figsize=(12, 10))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"Tesseract Logistics Scan: {image_name}")
    plt.axis('off')
    plt.show()

images_to_test = ['testing1.jpg', 'testing2.png', 'testing3.png', 'testing4.png']
for img_file in images_to_test:
    run_tesseract_logistics(img_file)