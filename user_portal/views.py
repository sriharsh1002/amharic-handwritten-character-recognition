from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from django.utils import timezone  # ← ADD THIS
from recognition.models import MLModel, Dataset, AmharicCharacter, RecognitionResult
from recognition.utils import preprocess_image, extract_features, get_cnn_feature_extractor
from django.conf import settings
import joblib
import os
from pathlib import Path
import numpy as np

@login_required
def user_dashboard(request):
    """User dashboard with recognition history"""
    from recognition.models import RecognitionResult
    
    # Get deployed model
    deployed_model = MLModel.objects.filter(is_deployed=True).first()
    
    # Get user's recent recognition results (last 10)
    recent_results = RecognitionResult.objects.filter(
        user=request.user
    ).select_related('model_used').order_by('-timestamp')[:10]
    
    # Count total recognitions
    total_recognitions = RecognitionResult.objects.filter(
        user=request.user
    ).count()
    
    # DEBUG: Print to console
    print("="*60)
    print(f"🔍 DASHBOARD DEBUG")
    print(f"User: {request.user.username}")
    print(f"Total recognitions: {total_recognitions}")
    print(f"Recent results count: {recent_results.count()}")
    print(f"Recent results: {list(recent_results)}")
    for r in recent_results:
        print(f"  - {r.predicted_label} ({r.confidence}%) at {r.timestamp}")
    print("="*60)
    
    context = {
        'deployed_model': deployed_model,
        'total_characters': AmharicCharacter.objects.count(),
        'recent_results': recent_results,
        'total_recognitions': total_recognitions,
    }
    return render(request, 'user_portal/dashboard.html', context)



@login_required
def upload_image(request):
    """Upload image for recognition"""
    return render(request, 'user_portal/upload.html')

@login_required
def recognize_character(request):
    """Recognize uploaded character"""
    print("="*60)
    print("🔍 RECOGNITION REQUEST RECEIVED")
    print(f"Method: {request.method}")
    print(f"Files: {list(request.FILES.keys())}")
    print("="*60)
    
    if request.method != 'POST':
        print("❌ Not POST method")
        return JsonResponse({'error': 'POST method required'}, status=400)
    
    if 'image' not in request.FILES:
        print("❌ No image in FILES")
        return JsonResponse({'error': 'No image uploaded'}, status=400)
    
    try:
        # Get deployed model
        print("📥 Getting deployed model...")
        model = MLModel.objects.filter(is_deployed=True).first()
        
        if not model:
            print("❌ No deployed model found")
            return JsonResponse({
                'error': 'No model deployed. Contact admin to deploy a trained model.'
            }, status=500)
        
        print(f"✅ Model: {model.name}")
        
        if not model.model_file:
            print("❌ Model file field is empty")
            return JsonResponse({
                'error': 'Model file not found. Model may not be trained yet.'
            }, status=500)
        
        # Load model and encoder
        model_path = os.path.join(settings.MEDIA_ROOT, model.model_file.name)
        encoder_path = str(model_path).replace('.joblib', '_encoder.joblib')
        
        print(f"📂 Model path: {model_path}")
        print(f"📂 Encoder path: {encoder_path}")
        
        if not os.path.exists(model_path):
            print(f"❌ Model file missing: {model_path}")
            return JsonResponse({
                'error': f'Model file missing: {model.model_file.name}'
            }, status=500)
        
        if not os.path.exists(encoder_path):
            print(f"❌ Encoder file missing: {encoder_path}")
            return JsonResponse({
                'error': 'Label encoder file missing. Retrain the model.'
            }, status=500)
        
        print("✅ Loading classifier...")
        classifier = joblib.load(model_path)
        
        print("✅ Loading label encoder...")
        label_encoder = joblib.load(encoder_path)
        
        # Get CNN
        print(f"✅ Loading CNN model: {model.cnn_model}...")
        cnn_model = get_cnn_feature_extractor(model.cnn_model)
        
        # Save uploaded image temporarily
        uploaded_file = request.FILES['image']
        temp_path = os.path.join(settings.MEDIA_ROOT, 'temp', uploaded_file.name)
        os.makedirs(os.path.dirname(temp_path), exist_ok=True)
        
        print(f"💾 Saving temp image: {temp_path}")
        with open(temp_path, 'wb+') as destination:
            for chunk in uploaded_file.chunks():
                destination.write(chunk)
        
        # Preprocess image
        print("🔄 Preprocessing image...")
        preprocessed = preprocess_image(temp_path, model.preprocessing_config)
        
        # Extract features
        print("🔄 Extracting features...")
        features = extract_features(preprocessed, cnn_model)
        print(f"✅ Features shape: {features.shape}")
        
        # Predict
        print("🤖 Predicting...")
        pred_encoded = classifier.predict([features])[0]
        probabilities = classifier.predict_proba([features])[0]
        
        # Decode to Amharic
        predicted_char = label_encoder.inverse_transform([pred_encoded])[0]
        confidence = float(np.max(probabilities))
        
        print(f"🎯 Predicted: {predicted_char} (confidence: {confidence*100:.2f}%)")
        
        # Get top 3 predictions
        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        top_3_predictions = []
        
        for idx in top_3_indices:
            char = label_encoder.inverse_transform([idx])[0]
            prob = float(probabilities[idx])
            top_3_predictions.append({
                'character': char,
                'confidence': prob * 100
            })
            print(f"   {char}: {prob*100:.2f}%")
        
        # ⭐ SAVE TO DATABASE ⭐
        from recognition.models import RecognitionResult
        
        print("💾 Saving result to database...")
        
        # Save uploaded image permanently
        from django.core.files.uploadedfile import InMemoryUploadedFile
        uploaded_file.seek(0)  # Reset file pointer
        
        # Find or create AmharicCharacter
        predicted_char_obj = AmharicCharacter.objects.filter(
            character_label=predicted_char
        ).first()
        
        # Create recognition result
        recognition_result = RecognitionResult.objects.create(
            user=request.user,
            uploaded_image=uploaded_file,  # Save the uploaded file
            predicted_character=predicted_char_obj,
            predicted_label=predicted_char,
            confidence=confidence * 100,
            model_used=model,
            top_predictions=top_3_predictions
        )
        
        print(f"✅ Saved result ID: {recognition_result.id}")
        
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            print("🗑️  Cleaned up temp file")
        
        print("✅ SUCCESS!")
        print("="*60)
        
        return JsonResponse({
            'success': True,
            'result_id': recognition_result.id,
            'image_url': recognition_result.uploaded_image.url if recognition_result.uploaded_image else None,
            'predicted_character': predicted_char,
            'confidence': confidence * 100,
            'top_predictions': top_3_predictions,
            'model_name': model.name,
            'model_accuracy': model.accuracy * 100 if model.accuracy else 0,
            'timestamp': recognition_result.timestamp.strftime('%b %d, %Y %I:%M %p')
        })
        
    except Exception as e:
        print("💥 ERROR OCCURRED:")
        import traceback
        traceback.print_exc()
        print("="*60)
        return JsonResponse({
            'error': f'Recognition failed: {str(e)}'
        }, status=500)


@login_required
def recognition_history(request):
    """View recognition history"""
    context = {
        'history': []
    }
    return render(request, 'user_portal/history.html', context)

@login_required
def submit_feedback(request, result_id):
    """Submit feedback for a recognition result"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST method required'}, status=400)
    
    try:
        from recognition.models import RecognitionResult
        
        # Get the result
        result = RecognitionResult.objects.get(id=result_id, user=request.user)
        
        # Get feedback data
        feedback_type = request.POST.get('feedback')
        correct_label = request.POST.get('correct_label', '')
        notes = request.POST.get('notes', '')
        
        # Update result
        result.user_feedback = feedback_type
        result.correct_label = correct_label if correct_label else None
        result.feedback_notes = notes if notes else None
        result.feedback_timestamp = timezone.now()
        result.save()
        
        print(f"✅ Feedback saved for result {result_id}: {feedback_type}")
        
        return JsonResponse({
            'success': True,
            'message': 'Thank you for your feedback!'
        })
        
    except RecognitionResult.DoesNotExist:
        return JsonResponse({'error': 'Result not found'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)