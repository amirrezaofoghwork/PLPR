import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from ultralytics import YOLO
import base64
from crnn_recognition import ctc_decode, convert_ids_to_text

def load_models(yolo_path, crnn_path):
    """Loads the YOLO and CRNN models."""
    yolo_model = YOLO(yolo_path)
    crnn_model = keras.models.load_model(crnn_path)
    return yolo_model, crnn_model

def preprocess_image(image):
    """Preprocesses the image for YOLO detection."""
    # Resize, normalize, etc.
    # Add your preprocessing steps here
    return image

def detect_license_plate(image, yolo_model, conf_threshold=0.5, iou_threshold=0.5, max_plates=3):
    """Detects license plates in the image using YOLO with speed optimizations."""
    results = yolo_model(image, conf=conf_threshold, iou=iou_threshold)
    all_boxes = []
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            all_boxes.append({
                'box': (x1, y1, x2, y2),
                'confidence': confidence,
                'area': (x2 - x1) * (y2 - y1)
            })
    
    # Sort by confidence, then by area (largest first)
    all_boxes.sort(key=lambda x: (x['confidence'], x['area']), reverse=True)
    
    # Limit to maximum plates for speed
    return all_boxes[:max_plates]

def batch_process_plates(plates, crnn_model, char_to_id_mapping):
    """Process multiple plates in batch for better performance."""
    if not plates:
        return []
    
    # Convert plates to the format expected by CRNN model
    processed_plates = []
    valid_indices = []
    
    for i, plate in enumerate(plates):
        if plate is not None and plate.size > 0:
            # Convert BGR to grayscale and resize for CRNN
            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (128, 32))
            normalized = resized / 255.0
            processed = np.expand_dims(normalized, axis=-1)
            
            processed_plates.append(processed)
            valid_indices.append(i)
    
    if not processed_plates:
        return [{'predicted_seq': 'Unable to read'} for _ in plates]
    
    # Batch predict all plates at once
    batch_plates = np.stack(processed_plates)
    predictions = crnn_model.predict(batch_plates, verbose=0)  # Disable verbose for speed
    
    # Process results
    results = []
    pred_idx = 0
    
    for i in range(len(plates)):
        if i in valid_indices:
            # Decode the prediction (preserve batch dimension)
            predicted_ids = ctc_decode(predictions[pred_idx:pred_idx+1], char_to_id_mapping)
            predicted_seq = convert_ids_to_text(predicted_ids, char_to_id_mapping)
            results.append({'predicted_seq': predicted_seq})
            pred_idx += 1
        else:
            results.append({'predicted_seq': 'Unable to read'})
    
    return results

def crop_license_plate(image, box):
    """Crops the license plate from the image given the bounding box."""
    if box is None:
        return None
    x1, y1, x2, y2 = box
    cropped_plate = image[y1:y2, x1:x2]
    return cropped_plate

def decode_plate(image, crnn_model):
    """Decodes the license plate from the cropped image using CRNN."""
    # Add your CRNN decoding logic here
    return "ABC123"  # Placeholder

def highlight_license_plate(image, boxes):
    """Highlights all license plates in the original image."""
    if not boxes:
        return image
    
    highlighted_image = image.copy()
    for i, plate_info in enumerate(boxes):
        x1, y1, x2, y2 = plate_info['box']
        confidence = plate_info['confidence']
        
        # Draw rectangle with different colors for each plate
        color = (0, 255, 0) if i == 0 else (255, 0, 0)  # Green for first, red for others
        cv2.rectangle(highlighted_image, (x1, y1), (x2, y2), color, 3)
        
        # Add confidence score and plate number
        label = f"Plate {i+1}: {confidence:.2f}"
        cv2.putText(highlighted_image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    return highlighted_image

def encode_image(image):
    """Encodes the image to base64."""
    _, img_encoded = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(img_encoded).decode('utf-8')
    return img_base64