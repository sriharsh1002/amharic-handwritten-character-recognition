from django.urls import path
from . import views

app_name = 'admin_panel'

urlpatterns = [
    path('dashboard/', views.admin_dashboard, name='dashboard'),
    path('dataset/', views.dataset_management, name='dataset'),
    path('dataset/upload/', views.upload_dataset, name='upload_dataset'),
    path('dataset/delete/<int:dataset_id>/', views.delete_dataset, name='delete_dataset'),
    path('preprocessing/', views.preprocessing_config, name='preprocessing'),
    path('preprocessing/create/', views.create_preprocessing_config, name='create_preprocessing'),
    path('preprocessing/activate/<int:config_id>/', views.activate_config, name='activate_config'),
    path('models/', views.model_management, name='models'),
    path('models/create/', views.create_model, name='create_model'),
    path('models/train/<int:model_id>/', views.train_model, name='train_model'),
    path('models/deploy/<int:model_id>/', views.deploy_model, name='deploy_model'),
    path('models/detail/<int:model_id>/', views.model_detail, name='model_detail'),
    path('feedback/', views.feedback_analysis, name='feedback'),
    
    # User Management (NEW)
    path('users/', views.user_management, name='user_management'),
    path('users/create/', views.create_user, name='create_user'),
    path('users/toggle-status/<int:user_id>/', views.toggle_user_status, name='toggle_user_status'),
    path('users/toggle-admin/<int:user_id>/', views.toggle_admin_status, name='toggle_admin_status'),
    path('users/delete/<int:user_id>/', views.delete_user, name='delete_user'),
    path('users/reset-password/<int:user_id>/', views.reset_user_password, name='reset_user_password'),
]
