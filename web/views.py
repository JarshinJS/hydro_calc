"""Views for the hydrostatic analysis web interface — upgraded with REST API."""

import os
import json
import base64
import tempfile

from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings

from web.forms import OffsetUploadForm
from core.pipeline import run_pipeline
from visualization.plots import (
    plot_gz_curve,
    plot_sectional_area_curve,
    plot_kn_curve,
)
from visualization.export import export_results_csv, export_results_excel_hackathon


def upload_view(request):
    """Handle offset table upload and display analysis results (HTML UI)."""
    if request.method == 'POST':
        form = OffsetUploadForm(request.POST, request.FILES)
        if form.is_valid():
            uploaded_file = request.FILES['file']
            draft   = form.cleaned_data.get('draft')
            kg      = form.cleaned_data.get('kg')
            density = form.cleaned_data.get('density') or 1.025

            upload_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
            os.makedirs(upload_dir, exist_ok=True)
            file_path = os.path.join(upload_dir, uploaded_file.name)

            with open(file_path, 'wb') as f:
                for chunk in uploaded_file.chunks():
                    f.write(chunk)

            try:
                results = run_pipeline(file_path, draft=draft, kg=kg, density=density)

                gz_plot = plot_gz_curve(results['gz_curve'])
                sa_plot = plot_sectional_area_curve(
                    results['input']['stations'],
                    results['sectional_areas'],
                )
                kn_plot = plot_kn_curve(results['kn_curve'])

                # Export results for download
                csv_path   = os.path.join(upload_dir, 'results.csv')
                excel_path = os.path.join(upload_dir, 'results_hackathon.xlsx')
                export_results_csv(results, csv_path)
                export_results_excel_hackathon(results, excel_path)

                context = {
                    'results':      results,
                    'gz_plot':      gz_plot,
                    'sa_plot':      sa_plot,
                    'kn_plot':      kn_plot,
                    'results_json': json.dumps(results, indent=2, default=str),
                    'particulars':  results.get('main_particulars', {}),
                }
                return render(request, 'web/result.html', context)

            except (ValueError, FileNotFoundError) as e:
                form.add_error(None, str(e))
            except Exception as e:
                form.add_error(None, f'Unexpected error: {e}')
            finally:
                if os.path.exists(file_path):
                    os.remove(file_path)
    else:
        form = OffsetUploadForm()

    return render(request, 'web/upload.html', {'form': form})


@csrf_exempt
def api_analyze_view(request):
    """REST API endpoint — accepts JSON or multipart POST, returns JSON results.

    JSON body:
        {
            "file_b64": "<base64-encoded file bytes>",
            "filename": "offsets.xlsx",
            "draft":    6.0,          (optional)
            "kg":       5.5,          (optional)
            "density":  1.025,        (optional)
            "heel_angles": [0,5,...,90]  (optional)
        }

    OR send as multipart/form-data with field 'file' and optional
    'draft', 'kg', 'density' fields.

    Returns HTTP 200 with JSON results dict, or HTTP 400/500 on error.
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required.'}, status=405)

    try:
        content_type = request.content_type or ''

        if 'application/json' in content_type:
            payload  = json.loads(request.body)
            file_b64 = payload.get('file_b64', '')
            filename = payload.get('filename', 'upload.xlsx')
            draft    = payload.get('draft')
            kg       = payload.get('kg')
            density  = float(payload.get('density', 1.025))
            heel_angles = payload.get('heel_angles')

            # Decode base64 file into a temp file.
            file_bytes = base64.b64decode(file_b64)
            ext = os.path.splitext(filename)[-1].lower() or '.xlsx'
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

        else:
            # Multipart form
            if 'file' not in request.FILES:
                return JsonResponse({'error': 'No file uploaded.'}, status=400)
            f       = request.FILES['file']
            draft   = _parse_float(request.POST.get('draft'))
            kg      = _parse_float(request.POST.get('kg'))
            density = float(request.POST.get('density') or 1.025)
            heel_angles = None

            ext = os.path.splitext(f.name)[-1].lower() or '.xlsx'
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                for chunk in f.chunks():
                    tmp.write(chunk)
                tmp_path = tmp.name

        try:
            results = run_pipeline(
                tmp_path,
                draft=draft,
                kg=kg,
                density=density,
                heel_angles=heel_angles,
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return JsonResponse(results, status=200)

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def _parse_float(val):
    """Safely parse an optional float from a POST string."""
    try:
        return float(val) if val not in (None, '', 'null') else None
    except (TypeError, ValueError):
        return None
