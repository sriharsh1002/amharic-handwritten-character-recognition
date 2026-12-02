from django.contrib import admin
from .models import (
    AmharicCharacter, 
    Dataset, 
    PreprocessingConfig, 
    MLModel,
    RecognitionResult
)


@admin.register(AmharicCharacter)
class AmharicCharacterAdmin(admin.ModelAdmin):
    list_display = ['character_label', 'unicode_value', 'description']
    search_fields = ['character_label', 'unicode_value']


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ['id', 'character', 'uploaded_by', 'is_training', 'uploaded_at']
    list_filter = ['is_training', 'uploaded_at', 'character']
    search_fields = ['character__character_label']
    date_hierarchy = 'uploaded_at'


@admin.register(PreprocessingConfig)
class PreprocessingConfigAdmin(admin.ModelAdmin):
    list_display = ['name', 'target_size', 'is_active', 'created_at']
    list_filter = ['is_active', 'normalization_method']
    search_fields = ['name']


@admin.register(MLModel)
class MLModelAdmin(admin.ModelAdmin):
    list_display = ['name', 'cnn_model', 'classifier', 'status', 'accuracy', 'is_deployed', 'created_at']
    list_filter = ['status', 'is_deployed', 'cnn_model', 'classifier']
    search_fields = ['name']
    date_hierarchy = 'created_at'


@admin.register(RecognitionResult)
class RecognitionResultAdmin(admin.ModelAdmin):
    list_display = ['user', 'predicted_label', 'confidence', 'model_used', 'timestamp']
    list_filter = ['timestamp', 'model_used']
    search_fields = ['user__username', 'predicted_label']
    date_hierarchy = 'timestamp'
    readonly_fields = ['timestamp']
    
    def confidence_display(self, obj):
        return f"{obj.confidence:.2f}%"
    confidence_display.short_description = 'Confidence'
