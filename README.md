# HydroCalc — Ship Hydrostatic Analysis System ⚓

HydroCalc is a production-grade, tightly-decoupled hydrostatics and intact stability computation engine built for naval architecture applications. Originally developed for the **HydroHackathon (WAVEZ 2026)**, the project strictly separates the pure numerical Python core (`core/`) from the Django-based web interface (`web/`), allowing the domain logic to seamlessly integrate into APIs, CLI tools, or the provided interactive dashboard.

## 🌟 Key Features

* **High-Fidelity 3D Engine:** Evolved from a rigid 2D grid-based system, the engine now natively parses and processes scattered 3D point cloud data (X, Y, Z coordinates) for accurate hull reconstruction.
* **Advanced Numerical Engine:** Utilizes non-uniform Trapezoidal and Simpson's 1/3 & 3/8 composite rules to integrate unstructured hull geometry. Employs a deterministic polygon intersection boundary solver for precise volumetric integration across 3D grouped boundaries intersecting at arbitrary heel angles.
* **Hydrostatic Properties:** Computes Displacement, Draft, Volume, TPC, MCT, and Waterplane Area from first principles.
* **Form Coefficients:** Accurately derives Block ($C_b$), Prismatic ($C_p$), Waterplane ($C_{wp}$), and Midship ($C_m$) coefficients.
* **Buoyancy & Floatation Centers:** Calculates Longitudinal Center of Buoyancy (LCB), Longitudinal Center of Flotation (LCF), and vertical Center of Buoyancy (KB).
* **Intact Stability Analysis:** Analyzes Transverse & Longitudinal Metacentric Heights (GM, $GM_L$), Metacentric Radii (BM, $BM_L$), and Keel to Metacenter (KM). Implements rigorous volumetric bisection iterations solving exact equivalent displacement mapping for robust high-fidelity KN and GZ righting lever curves.
* **Dynamic Plotting:** Generates analytical GZ Righting Lever curves, KN Cross-Curves, and Longitudinal Sectional Area curves using Matplotlib.
* **Professional Web Interface:** A dark-themed, glassmorphic UI avoiding heavyweight frameworks, returning dynamic encoded Base64 graphing without file bloat.

## 🏗️ Architecture

The system is rigorously partitioned into distinct domains:
```text
hydro_project/
├── config/           # Django Project settings and WSGI/ASGI entrypoints
├── core/             # 🔥 Pure Python Numerical Domain Engine (Zero Django dependency)
│   ├── geometry/     # 3D Hull reconstruction, offset processing, sectional interpolations
│   ├── hydrostatics/ # Volumetric and waterplane mathematical integrations
│   ├── io/           # Excel/CSV/XYZ point cloud readers and robust matrix validators
│   ├── numerics/     # Foundational calculus integrations (Simpson's, Trapezoidal)
│   ├── stability/    # Intact stability parameters, scattered data curves, and Scribanti formulas
│   ├── validation/   # Data validation logic for inputs
│   ├── hydro_engine.py # Core object-oriented engine orchestrating calculations
│   └── pipeline.py   # Primary entry point aggregating logic into JSON-serializable dictionaries
├── media/            # Storage for uploaded files (e.g., offset tables, point clouds)
├── static/           # Static assets for the web interface
├── tests/            # Independent unit testing suite for the numerical core
├── visualization/    # Matplotlib graphing pipelines and structured CSV data exporters
├── web/              # Django App bridging standard requests into the pipeline
├── smoke_test.py     # End-to-end integration and smoke testing script
├── check_gz.py       # Utility for verifying GZ (Righting Lever) curve logic
└── generate_parsed_offsets.py # CLI utility to parse and output clean offset structures
```

## 📋 Input Data Format

The application expects ship geometry in an Offset Table format (.csv, .xlsx) or generic 3D point cloud coordinate files. 

### 1. 3D Scattered Point Data (XYZ)
* **Unstructured Data:** The parser robustly extracts the top 3 numeric columns representing X (Station), Y (Half-Breadth), and Z (Waterline) coordinates from CSVs or Excel spreadsheets.
* **Duplicate/Overlap Handling:** The system automatically groups, sorts, and filters coordinates, averting structural mesh self-intersection and smoothly handling deck overlaps.

### 2. Standard Offset Table
1. **Top Row (Headers):** Represents the waterline heights ($z$) in meters from the Keel.
2. **First Column (Index):** Represents the station positions ($x$) in meters from the Aft Perpendicular (AP).
3. **Internal Cells:** Contain the local Half-Breadth offsets ($y$) in meters at the specific (station, waterline) intersection.

*The parser is designed to be highly robust and uses regex mapping to filter out trailing commas and Excel bloat strings (e.g., standardizing `Unnamed: X` columns).*

## 🚀 Installation & Setup

1. **Clone the Repository** and navigate to the project directory:
   ```bash
   cd hydro_project
   ```

2. **Create and Activate a Virtual Environment:**
   *(Recommended to ensure isolated dependencies)*
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/Mac:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize Local Database & Static Configurations:**
   *(Primarily sets up Django's CSRF and session stores)*
   ```bash
   python manage.py migrate
   ```

## 💻 Usage

To run the full Interactive Web Dashboard:

1. Start the Django development server:
   ```bash
   python manage.py runserver
   ```
2. Navigate your browser to: `http://127.0.0.1:8000/`
3. Upload your Offset Table or XYZ coordinates, configure your desired *Design Draft* and *KG*, and run the analysis. The application creates all charts, parameters, and tables analytically in real-time.

## 🧪 Testing

The codebase includes an extensive unit test suite verifying mathematical derivations against closed-form analytical geometric shapes (e.g., perfect rectangular barges, linear triangular prisms) and ensures stability curve validity across complex 3D meshes.

Execute the test suite isolated to ensure core integrity is respected:
```bash
python -m unittest discover tests
```

## 🛠️ Technology Stack
* **Python 3.11+**
* **Django** (Web Application, Requests, Security Routing)
* **NumPy & Pandas** (Matrix algebra, 3D point processing, vectorized calculation operations, file parsing)
* **Matplotlib** (Curve generation and visualization graphing)
* **Vanilla CSS / Custom Tokens** (Frontend Styling system)
