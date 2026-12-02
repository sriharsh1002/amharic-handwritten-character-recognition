from django.db import models
from django.contrib.auth.models import User
import os


def dataset_upload_path(instance, filename):
    return f'datasets/{instance.character.character_label}/{filename}'


def model_upload_path(instance, filename):
    return f'models/{filename}'


def user_upload_path(instance, filename):
    return f'uploads/{instance.user.username}/{filename}'


class AmharicCharacter(models.Model):
    character_label = models.CharField(max_length=10, unique=True)
    unicode_value = models.CharField(max_length=10)
    description = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return self.character_label
    
    class Meta:
        ordering = ['character_label']


class Dataset(models.Model):
    character = models.ForeignKey(AmharicCharacter, on_delete=models.CASCADE, related_name='images')
    image = models.ImageField(upload_to=dataset_upload_path)
    uploaded_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True)
    is_training = models.BooleanField(default=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.character.character_label} - {self.image.name}"
    
    class Meta:
        ordering = ['-uploaded_at']


class PreprocessingConfig(models.Model):
    name = models.CharField(max_length=100, unique=True)
    target_size = models.IntegerField(default=224)
    binarization_threshold = models.IntegerField(default=127)
    normalization_method = models.CharField(
        max_length=20,
        choices=[('minmax', 'Min-Max'), ('standard', 'Standard'), ('none', 'None')],
        default='minmax'
    )
    apply_clahe = models.BooleanField(default=True)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def save(self, *args, **kwargs):
        if self.is_active:
            PreprocessingConfig.objects.filter(is_active=True).update(is_active=False)
        super().save(*args, **kwargs)
    
    def __str__(self):
        return self.name


class MLModel(models.Model):
    CNN_CHOICES = [
        ('alexnet', 'AlexNet'),
        ('vgg16', 'VGG16'),
        ('vgg19', 'VGG19'),
        ('resnet50', 'ResNet50'),
    ]
    
    CLASSIFIER_CHOICES = [
        ('svm', 'Support Vector Machine'),
        ('random_forest', 'Random Forest'),
        ('xgboost', 'XGBoost'),
    ]
    
    STATUS_CHOICES = [
        ('untrained', 'Untrained'),
        ('training', 'Training'),
        ('trained', 'Trained'),
        ('deployed', 'Deployed'),
        ('failed', 'Failed'),
    ]
    
    name = models.CharField(max_length=100, unique=True)
    cnn_model = models.CharField(max_length=20, choices=CNN_CHOICES)
    classifier = models.CharField(max_length=20, choices=CLASSIFIER_CHOICES)
    preprocessing_config = models.ForeignKey(PreprocessingConfig, on_delete=models.SET_NULL, null=True)
    model_file = models.FileField(upload_to=model_upload_path, blank=True, null=True)
    feature_extractor_file = models.FileField(upload_to=model_upload_path, blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='untrained')
    is_deployed = models.BooleanField(default=False)
    
    # Performance Metrics
    accuracy = models.FloatField(null=True, blank=True)
    precision = models.FloatField(null=True, blank=True)
    recall = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    training_time = models.FloatField(null=True, blank=True, help_text="Training time in seconds")
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    trained_at = models.DateTimeField(null=True, blank=True)
    
    def save(self, *args, **kwargs):
        if self.is_deployed:
            MLModel.objects.filter(is_deployed=True).update(is_deployed=False)
        super().save(*args, **kwargs)
    
    def __str__(self):
        return f"{self.name} ({self.cnn_model} + {self.classifier})"
    
    class Meta:
        ordering = ['-created_at']


class RecognitionResult(models.Model):
    """Store user recognition history with feedback"""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='recognition_results')
    uploaded_image = models.ImageField(upload_to='recognition_uploads/', null=True, blank=True)
    predicted_character = models.ForeignKey(AmharicCharacter, on_delete=models.SET_NULL, null=True, blank=True)
    predicted_label = models.CharField(max_length=10, default='')
    confidence = models.FloatField()
    model_used = models.ForeignKey(MLModel, on_delete=models.SET_NULL, null=True, blank=True)
    top_predictions = models.JSONField(default=list)
    timestamp = models.DateTimeField(auto_now_add=True)
    
    # User Feedback Fields
    user_feedback = models.CharField(
        max_length=20,
        choices=[
            ('correct', 'Correct'),
            ('incorrect', 'Incorrect'),
            ('unsure', 'Unsure')
        ],
        null=True,
        blank=True,
        help_text="User's feedback on prediction accuracy"
    )
    correct_label = models.CharField(
        max_length=10, 
        blank=True, 
        null=True, 
        help_text="User-provided correct label if prediction was wrong"
    )
    feedback_notes = models.TextField(
        blank=True, 
        null=True, 
        help_text="Additional feedback from user"
    )
    feedback_timestamp = models.DateTimeField(
        null=True, 
        blank=True,
        help_text="When the feedback was submitted"
    )
    
    class Meta:
        ordering = ['-timestamp']
        verbose_name = 'Recognition Result'
        verbose_name_plural = 'Recognition Results'
        indexes = [
            models.Index(fields=['-timestamp']),
            models.Index(fields=['user', '-timestamp']),
        ]
    
    def __str__(self):
        return f"{self.user.username} - {self.predicted_label} ({self.confidence:.2f}%)"
    
    @property
    def is_feedback_given(self):
        """Check if user has provided feedback"""
        return self.user_feedback is not None
    
    @property
    def feedback_status_display(self):
        """Get human-readable feedback status"""
        if not self.user_feedback:
            return "No feedback"
        return dict(self._meta.get_field('user_feedback').choices).get(self.user_feedback, "Unknown")
