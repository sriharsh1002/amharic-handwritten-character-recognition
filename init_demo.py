import os
import django
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'amharic_project.settings')
django.setup()

from recognition.models import AmharicCharacter, MLModel, PreprocessingConfig
from django.conf import settings

def initialize_demo():
    print("🚀 Initializing Demo Environment...")
    
    # 1. Create Preprocessing Config
    config, created = PreprocessingConfig.objects.get_or_create(
        name="Default Config",
        defaults={
            'target_size': 224,
            'binarization_threshold': 127,
            'normalization_method': 'minmax',
            'apply_clahe': True,
            'is_active': True
        }
    )
    if created:
        print("✅ Created default preprocessing config")

    # 2. Create Characters
    chars = [
        ('ሀ', 'he'), ('ሁ', 'hu'), ('ሂ', 'hi'), ('ሃ', 'ha'), ('ሄ', 'he2'), ('ህ', 'he3'), ('ሆ', 'ho')
    ]
    
    char_objs = []
    for amharic, label in chars:
        char, created = AmharicCharacter.objects.get_or_create(
            character_label=amharic,
            defaults={'unicode_value': hex(ord(amharic))}
        )
        char_objs.append(char)
        if created:
            print(f"✅ Created character: {amharic}")

    # 3. Create a Mock Model File
    models_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    model_filename = 'demo_model_v1.joblib'
    model_path = os.path.join(models_dir, model_filename)
    encoder_path = model_path.replace('.joblib', '_encoder.joblib')
    
    if not os.path.exists(model_path) or True: # Force recreate for feature fix
        print("🤖 Training dummy model (4096 features)...")
        X = np.random.rand(20, 4096)
        y = [c[0] for c in chars] * 2 + [chars[0][0]] * (20 - len(chars)*2)
        
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        clf = RandomForestClassifier(n_estimators=10)
        clf.fit(X, y_encoded)
        
        joblib.dump(clf, model_path)
        joblib.dump(le, encoder_path)
        print(f"💾 Saved dummy model to {model_path}")

    # 4. Create MLModel Entry
    db_model, created = MLModel.objects.get_or_create(
        name="Demo Hybrid Model",
        defaults={
            'cnn_model': 'alexnet',
            'classifier': 'random_forest',
            'accuracy': 85.5,
            'status': 'deployed',
            'is_deployed': True,
            'preprocessing_config': config
        }
    )
    
    db_model.model_file = f'models/{model_filename}'
    db_model.is_deployed = True
    db_model.status = 'deployed'
    db_model.preprocessing_config = config
    db_model.save()
    
    print("✨ Demo initialization complete!")
    print(f"Current Model: {db_model.name} (Deployed: {db_model.is_deployed})")

if __name__ == "__main__":
    initialize_demo()
