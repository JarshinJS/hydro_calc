"""File upload form for offset table submission — upgraded with density field."""

from django import forms


class OffsetUploadForm(forms.Form):
    """Form for uploading an offset table and specifying design parameters."""

    file = forms.FileField(
        label='Offset Table File',
        help_text='Accepted formats: .xlsx, .xls, .csv',
        widget=forms.ClearableFileInput(attrs={
            'accept': '.xlsx,.xls,.csv',
            'class': 'form-control',
            'id': 'id_file',
        }),
    )

    draft = forms.FloatField(
        required=False,
        label='Design Draft (m)',
        help_text='Leave blank to use maximum waterline from data.',
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'step': '0.01',
            'placeholder': 'e.g. 6.0',
            'id': 'id_draft',
        }),
    )

    kg = forms.FloatField(
        required=False,
        label='KG — Vertical Centre of Gravity (m)',
        help_text='Leave blank for automatic estimate (0.6 × draft).',
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'step': '0.01',
            'placeholder': 'e.g. 5.5',
            'id': 'id_kg',
        }),
    )

    density = forms.FloatField(
        required=False,
        initial=1.025,
        label='Water Density ρ (t/m³)',
        help_text='1.025 = salt water, 1.000 = fresh water.',
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'step': '0.001',
            'placeholder': '1.025',
            'id': 'id_density',
        }),
    )

    def clean_file(self):
        uploaded = self.cleaned_data['file']
        ext = uploaded.name.rsplit('.', 1)[-1].lower()
        if ext not in ('xlsx', 'xls', 'csv'):
            raise forms.ValidationError(
                'Unsupported file type. Please upload .xlsx, .xls, or .csv.'
            )
        return uploaded

    def clean_density(self):
        val = self.cleaned_data.get('density')
        if val is None:
            return 1.025
        if not (0.9 <= val <= 1.1):
            raise forms.ValidationError(
                'Density must be between 0.900 and 1.100 t/m³.'
            )
        return val
