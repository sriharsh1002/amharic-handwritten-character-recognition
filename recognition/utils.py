import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models as torchvision_models
import joblib
from django.core.files.base import ContentFile
from io import BytesIO
import time
from .models import RecognitionResult, AmharicCharacter, PreprocessingConfig

def get_cnn_feature_extractor(cnn_model_name):
    """Load pre-trained CNN model for feature extraction"""
    if cnn_model_name == 'alexnet':
        model = torchvision_models.alexnet(pretrained=True)
        model.classifier = torch.nn.Sequential(*list(model.classifier.children())[:-1])
    elif cnn_model_name == 'vgg16':
        model = torchvision_models.vgg16(pretrained=True)
        model.classifier = torch.nn.Sequential(*list(model.classifier.children())[:-1])
    elif cnn_model_name == 'vgg19':
        model = torchvision_models.vgg19(pretrained=True)
        model.classifier = torch.nn.Sequential(*list(model.classifier.children())[:-1])
    elif cnn_model_name == 'resnet50':
        model = torchvision_models.resnet50(pretrained=True)
        model = torch.nn.Sequential(*list(model.children())[:-1])
    else:
        raise ValueError(f"Unsupported CNN model: {cnn_model_name}")
    
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    
    return model

def preprocess_image(image_path, config):
    """Preprocess image according to configuration"""
    # Read image
    if isinstance(image_path, str):
        img = cv2.imread(image_path)
    else:
        # Handle uploaded file
        img = cv2.imdecode(np.frombuffer(image_path.read(), np.uint8), cv2.IMREAD_COLOR)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE if enabled
    if config.apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    
    # Binarization
    _, binary = cv2.threshold(gray, config.binarization_threshold, 255, cv2.THRESH_BINARY)
    
    # Resize
    resized = cv2.resize(binary, (config.target_size, config.target_size))
    
    # Convert to RGB for CNN
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    
    # Normalize
    if config.normalization_method == 'minmax':
        normalized = rgb.astype(np.float32) / 255.0
    elif config.normalization_method == 'standard':
        mean = np.mean(rgb)
        std = np.std(rgb)
        normalized = (rgb - mean) / (std + 1e-7)
    else:
        normalized = rgb.astype(np.float32)
    
    return normalized

def extract_features(preprocessed_image, cnn_model):
    """Extract features using CNN"""
    # Convert to PIL Image
    pil_img = Image.fromarray((preprocessed_image * 255).astype(np.uint8))
    
    # Transform for PyTorch
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(pil_img).unsqueeze(0)
    
    # Extract features
    with torch.no_grad():
        features = cnn_model(img_tensor)
        features = features.squeeze().numpy()
    
    return features

def recognize_character_from_image(image_file, ml_model, user):
    """Complete recognition pipeline"""
    start_preprocess = time.time()
    
    # Get active preprocessing config
    config = ml_model.preprocessing_config
    if not config:
        config = PreprocessingConfig.objects.filter(is_active=True).first()
    
    # Preprocess image
    preprocessed = preprocess_image(image_file, config)
    preprocess_time = time.time() - start_preprocess
    
    # Extract features
    start_recognition = time.time()
    cnn_model = get_cnn_feature_extractor(ml_model.cnn_model)
    features = extract_features(preprocessed, cnn_model)
    
    # Load classifier
    classifier = joblib.load(ml_model.model_file.path)
    
    # Predict probabilities for all classes
    probabilities = classifier.predict_proba([features])[0]

    recognition_time = time.time() - start_recognition

    # Map probabilities to characters (ordered by classifier classes)
    # Try to get class labels: classifiers trained here may output string labels
    try:
        class_labels = classifier.classes_
    except Exception:
        # Fallback: use all AmharicCharacter order
        class_labels = [c.character_label for c in AmharicCharacter.objects.all().order_by('character_label')]

    # Ensure mapping length matches
    if len(class_labels) != len(probabilities):
        # Truncate or extend mapping conservatively
        all_chars = list(AmharicCharacter.objects.all().order_by('character_label'))
        class_labels = [c.character_label for c in all_chars]

    # Build list of per-class results
    per_class = []
    for label, prob in zip(class_labels, probabilities):
        per_class.append({'character': label, 'probability': float(prob)})

    # Sort by probability descending
    per_class_sorted = sorted(per_class, key=lambda x: x['probability'], reverse=True)

    # Compute differences from top prediction (top_prob - prob)
    top_prob = per_class_sorted[0]['probability'] if per_class_sorted else 0.0
    for item in per_class_sorted:
        item['difference_from_top'] = float(top_prob - item['probability'])

    # Top prediction info
    predicted_label = per_class_sorted[0]['character'] if per_class_sorted else ''
    confidence = float(per_class_sorted[0]['probability']) if per_class_sorted else 0.0

    # Resolve FK if possible
    predicted_char_obj = None
    try:
        predicted_char_obj = AmharicCharacter.objects.filter(character_label=predicted_label).first()
    except Exception:
        predicted_char_obj = None

    # Save result into model fields that exist in RecognitionResult
    result = RecognitionResult.objects.create(
        user=user,
        uploaded_image=image_file if hasattr(RecognitionResult._meta.get_field('uploaded_image'), 'name') else None,
        model_used=ml_model,
        predicted_character=predicted_char_obj,
        predicted_label=predicted_label,
        confidence=confidence,
        top_predictions=per_class_sorted,
    )

    return result
def predict_character(image_path, model):
    """Predict character from image using trained model"""
    import joblib
    from pathlib import Path
    
    # Load model and encoder
    model_file = Path(settings.MEDIA_ROOT) / model.model_file.name
    encoder_file = str(model_file).replace('.joblib', '_encoder.joblib')
    
    classifier = joblib.load(model_file)
    label_encoder = joblib.load(encoder_file)
    
    # Get CNN
    cnn_model = get_cnn_feature_extractor(model.cnn_model)
    
    # Preprocess
    preprocessed = preprocess_image(image_path, model.preprocessing_config)
    features = extract_features(preprocessed, cnn_model)
    
    # Predict (numeric)
    pred_encoded = classifier.predict([features])[0]
    prob = classifier.predict_proba([features])[0]
    
    # Decode to Amharic
    pred_char = label_encoder.inverse_transform([pred_encoded])[0]
    confidence = float(np.max(prob))
    
    return pred_char, confidence
