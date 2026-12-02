import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'amharic_project.settings')
django.setup()

from recognition.models import MLModel

def deploy_real_model():
    m = MLModel.objects.filter(name='Amharic_Hybrid_v1.1').first()
    if m:
        m.is_deployed = True
        m.status = 'deployed'
        m.save()
        print(f"✅ Deployed real model: {m.name}")
    else:
        print("❌ Real model 'Amharic_Hybrid_v1.1' not found")

if __name__ == "__main__":
    deploy_real_model()
