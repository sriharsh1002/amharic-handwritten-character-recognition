from django.urls import path
from . import views

app_name = 'user_portal'

urlpatterns = [
    path('dashboard/', views.user_dashboard, name='dashboard'),
    path('upload/', views.upload_image, name='upload'),
    path('recognize/', views.recognize_character, name='recognize'),
    path('history/', views.recognition_history, name='history'),
    path('feedback/<int:result_id>/', views.submit_feedback, name='submit_feedback'),  # ← ADD THIS
]
