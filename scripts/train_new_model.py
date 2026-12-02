import os
import django
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'amharic_project.settings')
django.setup()

from recognition.models import MLModel, PreprocessingConfig
from recognition.train import train_hybrid_model

def main():
    print("🚀 Preparing new training session...")
    
    # Get or create preprocessing config
    config, created = PreprocessingConfig.objects.get_or_create(
        name='Default Config',
        defaults={
            'target_size': 224,
            'binarization_threshold': 127,
            'normalization_method': 'minmax',
            'apply_clahe': True,
            'is_active': True
        }
    )
    if not created:
        config.is_active = True
        config.save()
        
    # Create new model entry
    model_name = f"Amharic_VGG16_XGBoost_v2"
    model, created = MLModel.objects.get_or_create(
        name=model_name,
        defaults={
            'cnn_model': 'vgg16',
            'classifier': 'xgboost',
            'preprocessing_config': config,
            'status': 'training'
        }
    )
    
    print(f"📈 Model: {model.name}")
    print("⏳ Starting training (this may take a while)...")
    
    success = train_hybrid_model(model)
    
    if success:
        print("\n✅ Training completed successfully!")
        # Deploy it
        model.is_deployed = True
        model.status = 'deployed'
        model.save()
        print(f"🚀 Model {model.name} has been deployed!")
    else:
        print("\n❌ Training failed. Check console for details.")

if __name__ == "__main__":
    main()
