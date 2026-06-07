from django.urls import path
from web import views

app_name = 'web'

urlpatterns = [
    path('', views.upload_view, name='upload'),
    path('api/analyze/', views.api_analyze_view, name='api_analyze'),
]
