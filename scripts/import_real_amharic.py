import os
import django
import sys
from pathlib import Path
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'amharic_project.settings')
django.setup()

from django.contrib.auth.models import User
from recognition.models import AmharicCharacter, Dataset
from django.conf import settings

# Clear old dataset
print("🗑️  Clearing old dataset...")
Dataset.objects.all().delete()
AmharicCharacter.objects.all().delete()

# Re-import with ASCII-safe IDs
FOLDER1 = PROJECT_ROOT / "real_dataset" / "Handwritten-Amharic-character-Dataset-master" / "Amharic Character Dataset 1"
FOLDER2 = PROJECT_ROOT / "real_dataset" / "Handwritten-Amharic-character-Dataset-master" / "Amharic Character Dataset 2"

CHAR_MAP = {
    'he': 'ሀ', 'hu': 'ሁ', 'hi': 'ሂ', 'ha': 'ሃ',
    'le': 'ለ', 'lu': 'ሉ', 'li': 'ሊ', 'la': 'ላ',
    'me': 'መ', 'mu': 'ሙ', 'mi': 'ሚ', 'ma': 'ማ',
    're': 'ረ', 'ru': 'ሩ', 'ri': 'ሪ', 'ra': 'ራ',
    'se': 'ሰ', 'su': 'ሱ', 'si': 'ሲ', 'sa': 'ሳ',
    'be': 'በ', 'bu': 'ቡ', 'bi': 'ቢ', 'ba': 'ባ',
    'te': 'ተ', 'tu': 'ቱ', 'ti': 'ቲ', 'ta': 'ታ',
    'ne': 'ነ', 'nu': 'ኑ', 'ni': 'ኒ', 'na': 'ና',
    'a': 'አ', 'u': 'ኡ', 'i': 'ኢ', 'aa': 'ኣ',
    'ke': 'ከ', 'ku': 'ኩ', 'ki': 'ኪ', 'ka': 'ካ',
    'we': 'ወ', 'wu': 'ዉ', 'wi': 'ዊ', 'wa': 'ዋ',
    'ze': 'ዘ', 'zu': 'ዙ', 'zi': 'ዚ', 'za': 'ዛ',
    'ye': 'የ', 'yu': 'ዩ', 'yi': 'ዪ', 'ya': 'ያ',
    'de': 'ደ', 'du': 'ዱ', 'di': 'ዲ', 'da': 'ዳ',
    'ge': 'ገ', 'gu': 'ጉ', 'gi': 'ጊ', 'ga': 'ጋ',
    'fe': 'ፈ', 'fu': 'ፉ', 'fi': 'ፊ', 'fa': 'ፋ',
}

def get_char_id(char):
    """ASCII-safe ID for character"""
    return f"char_{ord(char)}"

user = User.objects.get(username='admin')
total = 0

print("📥 Importing with ASCII folder names...\n")

for folder in [FOLDER1, FOLDER2]:
    if not folder.exists():
        continue
    
    for img in list(folder.glob("*.jpg"))[:10000]:  # Limit to prevent overflow
        # Extract character
        name = img.name.lower()
        char = None
        for code, c in CHAR_MAP.items():
            if code in name:
                char = c
                break
        
        if not char:
            continue
        
        # Create character with ASCII ID
        char_obj, _ = AmharicCharacter.objects.get_or_create(
            character_label=char,
            defaults={'unicode_value': f'U+{ord(char):04X}'}
        )
        
        # Use ASCII-safe folder name (char_4608 instead of ሀ)
        safe_folder = get_char_id(char)
        dest = Path(settings.MEDIA_ROOT) / "datasets" / safe_folder / img.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        
        if not dest.exists():
            dest.write_bytes(img.read_bytes())
        
        Dataset.objects.create(
            character=char_obj,
            image=f"datasets/{safe_folder}/{img.name}",
            uploaded_by=user,
            is_training=True
        )
        total += 1
        
        if total % 1000 == 0:
            print(f"   {total} images...")

print(f"\n✅ Imported {total} images with ASCII-safe paths!")
print("🚀 Now train models!")
