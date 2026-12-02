from django.shortcuts import render, redirect
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.models import User
from django.contrib import messages
from django.http import HttpResponseRedirect
from django.views.decorators.csrf import csrf_protect
from .models import UserProfile

@csrf_protect
def login_view(request):
    """User login with admin detection"""
    if request.user.is_authenticated:
        if hasattr(request.user, 'profile') and request.user.profile.is_admin:
            return redirect('admin_panel:dashboard')
        return redirect('user_portal:dashboard')
    
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '').strip()
        
        if not username or not password:
            messages.error(request, 'Please enter username and password')
            return render(request, 'accounts/login.html')
        
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            # Auto-create profile if missing
            UserProfile.objects.get_or_create(user=user)
            
            # Redirect logic
            if hasattr(user, 'profile') and user.profile.is_admin:
                messages.success(request, f'Welcome Admin {user.username}!')
                return redirect('admin_panel:dashboard')
            else:
                messages.success(request, f'Welcome {user.username}!')
                return redirect('user_portal:dashboard')
        else:
            messages.error(request, 'Invalid username or password')
    
    return render(request, 'accounts/login.html')

@csrf_protect
def register_view(request):
    """User registration with profile creation"""
    if request.user.is_authenticated:
        messages.info(request, 'Already logged in')
        return redirect('user_portal:dashboard')
    
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip().lower()
        password = request.POST.get('password', '')
        password2 = request.POST.get('password2', '')
        phone = request.POST.get('phone', '').strip()
        
        # Validation
        errors = []
        if not username:
            errors.append('Username is required')
        elif len(username) < 3:
            errors.append('Username must be at least 3 characters')
        elif User.objects.filter(username=username).exists():
            errors.append('Username already exists')
        
        if not email:
            errors.append('Email is required')
        elif User.objects.filter(email=email).exists():
            errors.append('Email already registered')
        
        if len(password) < 6:
            errors.append('Password must be at least 6 characters')
        elif password != password2:
            errors.append('Passwords do not match')
        
        if errors:
            for error in errors:
                messages.error(request, error)
            return render(request, 'accounts/register.html')
        
        # Create user
        try:
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password
            )
            UserProfile.objects.create(
                user=user,
                phone=phone
            )
            messages.success(request, f'Account created for {username}! Please login.')
            return redirect('accounts:login')
        except Exception as e:
            messages.error(request, 'Registration failed. Try again.')
    
    return render(request, 'accounts/register.html')

def logout_view(request):
    """User logout"""
    if request.user.is_authenticated:
        username = request.user.username
        logout(request)
        messages.success(request, f'You have been logged out, {username}')
    return redirect('accounts:login')
