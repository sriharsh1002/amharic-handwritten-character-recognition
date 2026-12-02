import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'amharic_project.settings')
django.setup()

from recognition.models import MLModel

print(f"Total Models count: {MLModel.objects.count()}")
deployed_models = MLModel.objects.filter(is_deployed=True)
print(f"Deployed Models count: {deployed_models.count()}")
for m in deployed_models:
    print(f"  - {m.name} (File path: {m.model_file.path if m.model_file else 'None'}, Exists: {os.path.exists(m.model_file.path) if m.model_file else 'False'})")

all_models = MLModel.objects.all()
print("All Models:")
for m in all_models:
    print(f"  - {m.name}: is_deployed={m.is_deployed}, status={m.status}")
