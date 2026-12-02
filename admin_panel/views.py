from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.contrib.auth.models import User
from django.db.models import Count, Q
from accounts.models import UserProfile
from recognition.models import (
    Dataset, 
    AmharicCharacter, 
    PreprocessingConfig, 
    MLModel,
     RecognitionResult 
)
from recognition.train import train_hybrid_model
from django.http import JsonResponse
import threading
from functools import wraps


# Admin Required Decorator
def admin_required(view_func):
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect('accounts:login')
        
        # Auto-create profile for staff/superuser if missing
        if not hasattr(request.user, 'profile'):
            if request.user.is_staff or request.user.is_superuser:
                UserProfile.objects.get_or_create(user=request.user, defaults={'is_admin': True})
            else:
                # Redirect regular users visiting admin URLs
                messages.error(request, 'Admin access required')
                return redirect('user_portal:dashboard')
        
        # Final access check
        if not (request.user.is_staff or request.user.is_superuser or request.user.profile.is_admin):
            messages.error(request, 'Admin access required')
            return redirect('user_portal:dashboard')
            
        return view_func(request, *args, **kwargs)
    return wrapper


@admin_required
def admin_dashboard(request):
    """Admin dashboard with system statistics"""
    
    # Dataset statistics
    total_images = Dataset.objects.count()
    training_images = Dataset.objects.filter(is_training=True).count()
    characters = AmharicCharacter.objects.count()
    
    # Model statistics
    total_models = MLModel.objects.count()
    trained_models = MLModel.objects.filter(status='trained').count()
    deployed_models = MLModel.objects.filter(is_deployed=True).count()
    deployed_model = MLModel.objects.filter(is_deployed=True).first()
    
    # User statistics
    total_users = User.objects.count()
    admin_users = User.objects.filter(profile__is_admin=True).count()
    active_users = User.objects.filter(is_active=True).count()
    
    # Preprocessing configs
    preprocessing_configs = PreprocessingConfig.objects.count()
    active_config = PreprocessingConfig.objects.filter(is_active=True).first()
    
    # Get recent models
    recent_models = MLModel.objects.order_by('-created_at')[:5]
    
    # Character distribution (top 10)
    character_distribution = Dataset.objects.values(
        'character__character_label'
    ).annotate(count=Count('id')).order_by('-count')[:10]
    
    # Model performance
    model_performance = MLModel.objects.filter(
        status='trained', accuracy__isnull=False
    ).order_by('-accuracy')[:5]
    
    # ⭐ FEEDBACK STATISTICS ⭐
    # Get recent feedback (last 5)
    recent_feedback = RecognitionResult.objects.exclude(
        user_feedback__isnull=True
    ).select_related('user', 'model_used').order_by('-feedback_timestamp')[:5]
    
    # Count feedback types
    feedback_stats = {
        'total': RecognitionResult.objects.exclude(user_feedback__isnull=True).count(),
        'correct': RecognitionResult.objects.filter(user_feedback='correct').count(),
        'incorrect': RecognitionResult.objects.filter(user_feedback='incorrect').count(),
        'unsure': RecognitionResult.objects.filter(user_feedback='unsure').count(),
    }
    
    # Total recognition attempts
    total_recognitions = RecognitionResult.objects.count()
    
    context = {
        'total_images': total_images,
        'training_images': training_images,
        'characters': characters,
        'total_models': total_models,
        'trained_models': trained_models,
        'deployed_models': deployed_models,
        'deployed_model': deployed_model,
        'total_users': total_users,
        'admin_users': admin_users,
        'active_users': active_users,
        'preprocessing_configs': preprocessing_configs,
        'active_config': active_config,
        'recent_models': recent_models,
        'character_distribution': character_distribution,
        'model_performance': model_performance,
        'recent_feedback': recent_feedback,           # ← ADD
        'feedback_stats': feedback_stats,             # ← ADD
        'total_recognitions': total_recognitions,     # ← ADD
    }
    
    return render(request, 'admin_panel/dashboard.html', context)


@admin_required
def dataset_management(request):
    """Manage dataset upload/view"""
    datasets = Dataset.objects.select_related('character', 'uploaded_by').order_by('-uploaded_at')
    characters = AmharicCharacter.objects.annotate(image_count=Count('images'))
    
    context = {
        'datasets': datasets,
        'characters': characters
    }
    return render(request, 'admin_panel/dataset.html', context)


@admin_required
def upload_dataset(request):
    """Handle dataset upload"""
    if request.method == 'POST':
        character_label = request.POST.get('character_label')
        unicode_value = request.POST.get('unicode_value', '')
        is_training = request.POST.get('is_training') == 'on'
        images = request.FILES.getlist('images')
        
        if not character_label:
            messages.error(request, 'Character label is required')
        elif not images:
            messages.error(request, 'Please select images')
        else:
            # Create or get character
            character, _ = AmharicCharacter.objects.get_or_create(
                character_label=character_label,
                defaults={'unicode_value': unicode_value or f'U+{ord(character_label):04X}'}
            )
            
            # Upload images
            for image in images:
                Dataset.objects.create(
                    character=character,
                    image=image,
                    uploaded_by=request.user,
                    is_training=is_training
                )
            
            messages.success(request, f'Successfully uploaded {len(images)} images for "{character_label}"')
    
    return redirect('admin_panel:dataset')


@admin_required
def delete_dataset(request, dataset_id):
    """Delete dataset image"""
    dataset = get_object_or_404(Dataset, id=dataset_id)
    character = dataset.character.character_label
    
    # Delete file
    if dataset.image:
        dataset.image.delete(save=False)
    
    dataset.delete()
    messages.success(request, f'Image deleted for character "{character}"')
    return redirect('admin_panel:dataset')


@admin_required
def preprocessing_config(request):
    """Manage preprocessing settings"""
    configs = PreprocessingConfig.objects.all().order_by('-created_at')
    context = {'configs': configs}
    return render(request, 'admin_panel/preprocessing.html', context)


@admin_required
def create_preprocessing_config(request):
    """Create preprocessing config"""
    if request.method == 'POST':
        name = request.POST.get('name')
        target_size = int(request.POST.get('target_size', 224))
        binarization_threshold = int(request.POST.get('binarization_threshold', 127))
        normalization_method = request.POST.get('normalization_method', 'minmax')
        apply_clahe = request.POST.get('apply_clahe') == 'on'
        is_active = request.POST.get('is_active') == 'on'
        
        # Deactivate all if this is active
        if is_active:
            PreprocessingConfig.objects.update(is_active=False)
        
        PreprocessingConfig.objects.create(
            name=name,
            target_size=target_size,
            binarization_threshold=binarization_threshold,
            normalization_method=normalization_method,
            apply_clahe=apply_clahe,
            is_active=is_active
        )
        messages.success(request, f'Config "{name}" created')
    
    return redirect('admin_panel:preprocessing')


@admin_required
def activate_config(request, config_id):
    """Activate preprocessing config"""
    # Deactivate all
    PreprocessingConfig.objects.update(is_active=False)
    
    # Activate selected
    config = get_object_or_404(PreprocessingConfig, id=config_id)
    config.is_active = True
    config.save()
    
    messages.success(request, f'Config "{config.name}" activated')
    return redirect('admin_panel:preprocessing')


@admin_required
def model_management(request):
    """Manage ML models"""
    models = MLModel.objects.all().order_by('-created_at')
    configs = PreprocessingConfig.objects.all()
    
    context = {
        'models': models,
        'configs': configs
    }
    return render(request, 'admin_panel/models.html', context)


@admin_required
def create_model(request):
    """Create new ML model"""
    if request.method == 'POST':
        name = request.POST.get('name')
        cnn_model = request.POST.get('cnn_model')
        classifier = request.POST.get('classifier')
        preprocessing_config_id = request.POST.get('preprocessing_config')
        
        if not all([name, cnn_model, classifier, preprocessing_config_id]):
            messages.error(request, 'All fields are required')
        else:
            MLModel.objects.create(
                name=name,
                cnn_model=cnn_model,
                classifier=classifier,
                preprocessing_config_id=preprocessing_config_id
            )
            messages.success(request, f'Model "{name}" created successfully')
    
    return redirect('admin_panel:models')


@admin_required
def train_model(request, model_id):
    """Train selected model"""
    model = get_object_or_404(MLModel, id=model_id)
    
    if model.status == 'training':
        messages.warning(request, f'"{model.name}" is already training')
    else:
        # Set status to training
        model.status = 'training'
        model.save()
        
        # Train in background thread
        def train_thread():
            success = train_hybrid_model(model)
        
        thread = threading.Thread(target=train_thread)
        thread.start()
        
        messages.info(request, f'Training started for "{model.name}". Check back in a few minutes.')
    
    return redirect('admin_panel:models')


@admin_required
def deploy_model(request, model_id):
    """Deploy model for production"""
    model = get_object_or_404(MLModel, id=model_id)
    
    if model.status != 'trained':
        messages.error(request, 'Only trained models can be deployed')
    else:
        # Undeploy all other models
        MLModel.objects.filter(is_deployed=True).update(is_deployed=False, status='trained')
        
        # Deploy this model
        model.is_deployed = True
        model.status = 'deployed'
        model.save()
        
        messages.success(request, f'Model "{model.name}" deployed successfully!')
    
    return redirect('admin_panel:models')


@admin_required
def model_detail(request, model_id):
    """Model details page"""
    model = get_object_or_404(MLModel, id=model_id)
    context = {'model': model}
    return render(request, 'admin_panel/model_detail.html', context)


@admin_required
def feedback_analysis(request):
    """Feedback analysis dashboard"""
    
    # Get all feedback
    all_feedback = RecognitionResult.objects.exclude(user_feedback__isnull=True)
    
    # Count by feedback type
    total_feedback = all_feedback.count()
    positive_feedback = all_feedback.filter(user_feedback='correct').count()
    negative_feedback = all_feedback.filter(user_feedback='incorrect').count()
    unsure_feedback = all_feedback.filter(user_feedback='unsure').count()
    
    # Get recent feedback (last 20)
    recent_feedback = RecognitionResult.objects.exclude(
        user_feedback__isnull=True
    ).select_related('user', 'model_used').order_by('-feedback_timestamp')[:20]
    
    # Get incorrect predictions for retraining
    incorrect_predictions = RecognitionResult.objects.filter(
        user_feedback='incorrect'
    ).select_related('user', 'model_used').order_by('-feedback_timestamp')[:10]
    
    context = {
        'total_feedback': total_feedback,
        'positive_feedback': positive_feedback,
        'negative_feedback': negative_feedback,
        'unsure_feedback': unsure_feedback,
        'recent_feedback': recent_feedback,
        'incorrect_predictions': incorrect_predictions,
    }
    
    return render(request, 'admin_panel/feedback.html', context)


@admin_required
def user_management(request):
    """Manage all users"""
    users = User.objects.select_related('profile').order_by('-date_joined')
    
    # Statistics
    total_users = users.count()
    admin_count = users.filter(profile__is_admin=True).count()
    regular_count = total_users - admin_count
    active_count = users.filter(is_active=True).count()
    
    context = {
        'users': users,
        'total_users': total_users,
        'admin_count': admin_count,
        'regular_count': regular_count,
        'active_count': active_count,
    }
    return render(request, 'admin_panel/users.html', context)


@admin_required
def create_user(request):
    """Create new user"""
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        phone = request.POST.get('phone', '').strip()
        is_admin = request.POST.get('is_admin') == 'on'
        
        # Validation
        if not username or not password:
            messages.error(request, 'Username and password required')
            return redirect('admin_panel:user_management')
        
        if User.objects.filter(username=username).exists():
            messages.error(request, f'Username "{username}" already exists')
            return redirect('admin_panel:user_management')
        
        # Create user
        try:
            user = User.objects.create_user(username=username, email=email, password=password)
            UserProfile.objects.create(user=user, phone=phone, is_admin=is_admin)
            messages.success(request, f'User "{username}" created successfully')
        except Exception as e:
            messages.error(request, f'Error creating user: {str(e)}')
    
    return redirect('admin_panel:user_management')


@admin_required
def toggle_user_status(request, user_id):
    """Activate/deactivate user"""
    user = get_object_or_404(User, id=user_id)
    
    if user.id == request.user.id:
        messages.error(request, "Cannot deactivate your own account")
    else:
        user.is_active = not user.is_active
        user.save()
        status = "activated" if user.is_active else "deactivated"
        messages.success(request, f'User "{user.username}" {status}')
    
    return redirect('admin_panel:user_management')


@admin_required
def toggle_admin_status(request, user_id):
    """Make user admin or remove admin rights"""
    user = get_object_or_404(User, id=user_id)
    profile = user.profile
    
    if user.id == request.user.id:
        messages.error(request, "Cannot modify your own admin status")
    else:
        profile.is_admin = not profile.is_admin
        profile.save()
        status = "granted" if profile.is_admin else "revoked"
        messages.success(request, f'Admin rights {status} for "{user.username}"')
    
    return redirect('admin_panel:user_management')


@admin_required
def delete_user(request, user_id):
    """Delete user"""
    user = get_object_or_404(User, id=user_id)
    
    if user.id == request.user.id:
        messages.error(request, "Cannot delete your own account")
    else:
        username = user.username
        user.delete()
        messages.success(request, f'User "{username}" deleted successfully')
    
    return redirect('admin_panel:user_management')


@admin_required
def reset_user_password(request, user_id):
    """Reset user password"""
    user = get_object_or_404(User, id=user_id)
    
    if request.method == 'POST':
        new_password = request.POST.get('new_password', '')
        
        if len(new_password) < 6:
            messages.error(request, 'Password must be at least 6 characters')
        else:
            user.set_password(new_password)
            user.save()
            messages.success(request, f'Password reset for "{user.username}"')
    
    return redirect('admin_panel:user_management')
