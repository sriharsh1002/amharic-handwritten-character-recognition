import numpy as np
import torch
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder
import joblib
import time
from django.utils import timezone
from django.conf import settings
from .models import Dataset, AmharicCharacter, PreprocessingConfig
from .utils import preprocess_image, extract_features, get_cnn_feature_extractor
import os
from pathlib import Path

def train_hybrid_model(ml_model):
    """Train hybrid CNN-Classifier model"""
    try:
        print(f"🚀 Starting training for {ml_model.name}")
        
        # Get training data
        training_data = Dataset.objects.filter(is_training=True).select_related('character')
        total_count = training_data.count()
        
        print(f"📊 Found {total_count} training images")
        
        if total_count < 10:
            print("❌ Not enough training data (<10 images)")
            ml_model.status = 'failed'
            ml_model.save()
            return False
        
        # Get preprocessing config
        config = ml_model.preprocessing_config
        if not config:
            config = PreprocessingConfig.objects.filter(is_active=True).first()
        
        if not config:
            print("❌ No preprocessing config found")
            ml_model.status = 'failed'
            ml_model.save()
            return False
        
        # Load CNN feature extractor
        print(f"📥 Loading {ml_model.cnn_model}...")
        cnn_model = get_cnn_feature_extractor(ml_model.cnn_model)
        
        # Extract features
        print("🔄 Extracting features...")
        X = []
        y = []
        processed = 0
        skipped = 0
        
        for idx, data in enumerate(training_data, 1):
            try:
                # Build path
                image_path = os.path.join(settings.MEDIA_ROOT, data.image.name)
                
                # Check existence
                if not os.path.exists(image_path):
                    skipped += 1
                    continue
                
                # Preprocess and extract
                preprocessed = preprocess_image(image_path, config)
                features = extract_features(preprocessed, cnn_model)
                
                X.append(features)
                y.append(data.character.character_label)
                processed += 1
                
                if processed % 1000 == 0:
                    print(f"   Processed {processed}/{total_count}...")
                
            except Exception as e:
                skipped += 1
                continue
        
        if processed < 100:
            print(f"❌ Too few valid images ({processed})")
            ml_model.status = 'failed'
            ml_model.save()
            return False
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"✅ Extracted {len(X)} feature vectors (shape: {X.shape})")
        print(f"📝 Unique classes: {len(np.unique(y))}")
        if skipped > 0:
            print(f"⚠️  Skipped {skipped} files")
        
        # **LABEL ENCODING** (convert Amharic to numbers)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        print(f"🔢 Encoded labels: {label_encoder.classes_[:5]}... → [0, 1, 2, 3, 4...]")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        print(f"🔀 Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Train classifier
        print(f"🤖 Training {ml_model.classifier}...")
        start_time = time.time()
        
        if ml_model.classifier == 'svm':
            classifier = SVC(kernel='rbf', probability=True, random_state=42)
        elif ml_model.classifier == 'random_forest':
            classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif ml_model.classifier == 'xgboost':
            classifier = XGBClassifier(
                n_estimators=100, 
                random_state=42, 
                eval_metric='mlogloss', 
                n_jobs=-1,
                use_label_encoder=False  # Important!
            )
        else:
            print(f"❌ Unknown classifier")
            ml_model.status = 'failed'
            ml_model.save()
            return False
        
        classifier.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_pred = classifier.predict(X_test)
        
        # Decode back to Amharic for metrics
        y_test_decoded = label_encoder.inverse_transform(y_test)
        y_pred_decoded = label_encoder.inverse_transform(y_pred)
        
        accuracy = accuracy_score(y_test_decoded, y_pred_decoded)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test_decoded, y_pred_decoded, average='weighted', zero_division=0
        )
        
        print(f"\n📈 TRAINING RESULTS:")
        print(f"   ⏱️  Time: {training_time:.2f}s")
        print(f"   📊 Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   📊 Precision: {precision:.4f}")
        print(f"   📊 Recall: {recall:.4f}")
        print(f"   📊 F1-Score: {f1:.4f}")
        
        # Save model AND label encoder
        models_dir = os.path.join(settings.MEDIA_ROOT, 'models')
        os.makedirs(models_dir, exist_ok=True)
        
        model_filename = f"{ml_model.name.replace(' ', '_')}_{ml_model.classifier}.joblib"
        encoder_filename = f"{ml_model.name.replace(' ', '_')}_{ml_model.classifier}_encoder.joblib"
        
        model_path = os.path.join(models_dir, model_filename)
        encoder_path = os.path.join(models_dir, encoder_filename)
        
        # Save both
        joblib.dump(classifier, model_path)
        joblib.dump(label_encoder, encoder_path)
        
        print(f"💾 Saved model: {model_filename}")
        print(f"💾 Saved encoder: {encoder_filename}")
        
        # Update Django model
        ml_model.model_file.name = f"models/{model_filename}"
        ml_model.accuracy = float(accuracy)
        ml_model.precision = float(precision)
        ml_model.recall = float(recall)
        ml_model.f1_score = float(f1)
        ml_model.training_time = float(training_time)
        ml_model.status = 'trained'
        ml_model.trained_at = timezone.now()
        ml_model.save()
        
        print("✅ TRAINING SUCCESSFUL!\n")
        return True
        
    except Exception as e:
        print(f"💥 Training FAILED: {str(e)}")
        ml_model.status = 'failed'
        ml_model.save()
        import traceback
        traceback.print_exc()
        return False
