import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'amharic_project.settings')
django.setup()

from recognition.models import MLModel

m = MLModel.objects.filter(name='Amharic_Hybrid_v1.1').first()
if m:
    print(f"Name: {m.name}")
    print(f"File: {m.model_file.path if m.model_file else 'None'}")
    print(f"Exists: {os.path.exists(m.model_file.path) if m.model_file and m.model_file.name else 'False'}")
else:
    print("Model not found")
