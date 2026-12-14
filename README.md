# ASTRO-VET

**Exoplanet Detection and Validation using a Bayesian 3D-CNN Framework**

Final-year Computer Engineering project | 2026–2027 | Prototype in development

## Overview

Planetary transits cause small dips in stellar brightness. Eclipsing binaries, blended stars and instrumental noise can produce similar signals, making candidate vetting difficult.

ASTRO-VET explores an automated approach to TESS candidate vetting that preserves spatiotemporal pixel information and combines deep learning, uncertainty estimation and astrophysical checks.

## Proposed architecture

```mermaid
flowchart TD
 A["NASA MAST / TESS • FITS / TPF"] --> B["Sentinel • preprocessing and tensor construction"]
 B --> C["Bayesian 3D-CNN • candidate classification"]
 C --> D["MC Dropout • uncertainty estimation"]
 D --> E["Physics validator • PINN and astrophysical checks"]
 E --> F["Candidate report • class, confidence, uncertainty, remarks"]
 G["Celery + Redis • orchestration"] -.-> B
 G -.-> C
 H["DVC • data and model provenance"] -.-> B
 H -.-> E
 classDef current fill:#0e7490,color:#fff,stroke:#67e8f9
 classDef planned fill:#312e81,color:#fff,stroke:#a5b4fc
 class A,B current
 class C,D,E,F,G,H planned
```

Teal: data source and existing preprocessing prototype. Purple: proposed pipeline stages.

## Implementation status

| Module | Approach | Status |
| :--- | :--- | :--- |
| Sentinel | MAST queries, hard quality bitmask, aperture photometry, normalized and flattened light curves | Prototype present |
| Tensor dataset | FITS loading, CSV label matching, per-pixel Z-score normalization, padding/cropping | Prototype present |
| AI scanner | Bayesian 3D-CNN using PyTorch | Planned / not verified |
| Uncertainty | Monte Carlo Dropout; confidence calibration to be evaluated | Planned |
| Physics validator | PINN, centroid offsets, secondary eclipses, odd-even depth and transit-shape checks | Planned |
| Orchestration | Celery and Redis | Planned |
| Provenance | DVC dataset and model versioning | Planned |
| Candidate report | Classification, confidence, uncertainty and remarks | Planned |

The dataset returns a single-channel tensor of shape `[1, 18000, 15, 15]` by default. A batched 3D-CNN input would have shape `[B, 1, T, H, W]`. Candidate-window extraction and full training/evaluation remain development goals.

## Research methodology

1. Retrieve TESS photometry and target pixel files from MAST.
2. Clean and normalize data, preserving pixel topology; extract candidate transit windows.
3. Train a 3D-CNN to distinguish planet candidates from false positives.
4. Estimate predictive uncertainty using repeated stochastic dropout passes.
5. Screen candidates using astrophysical consistency checks and proposed physics-informed constraints.
6. Evaluate classification, uncertainty calibration and false-positive rejection before scaling to sector-level processing.

The research question is whether combining pixel-level information, uncertainty and physics checks can improve candidate prioritization compared with light-curve-only approaches. No performance or discovery claims are made at this stage.

## Technology stack

| Area | Tools |
| :--- | :--- |
| Scientific data | Python, Lightkurve, Astropy, NumPy, pandas |
| Visualization | Matplotlib |
| Deep learning | PyTorch |
| Planned infrastructure | Celery, Redis, DVC |

## Run the existing prototype

Python 3.10+ is recommended by the existing project documentation.

```bash
git clone https://github.com/Udayan6611/Astro-Vet.git
cd Astro-Vet
python -m venv .venv
```

Activate the environment: Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; Linux/macOS: `source .venv/bin/activate`.

```bash
pip install -r requirements.txt
pip install pandas
python src/sentinel.py
```

The Sentinel script queries TIC 261136679, sector 1, and saves a visualization under `notebooks/`. Internet access to MAST is required.

The tensor dataset expects downloaded FITS files under `data/` and a `data/sandbox_labels.csv` containing `tic_id` and `label` columns.

```bash
python src/dataset.py
```

These commands are based on inspected source files; execution has not been independently tested. The explicit pandas installation covers an import missing from the current requirements file.

## Roadmap

- [x] Sentinel and tensor dataset prototype present
- [ ] Prepare labelled planet and false-positive training data
- [ ] Build and train Bayesian 3D-CNN
- [ ] Evaluate MC Dropout uncertainty and calibration
- [ ] Implement and evaluate physics validation
- [ ] Integrate asynchronous processing and DVC
- [ ] Generate candidate reports and evaluate the full pipeline

Target completion: March 2027, as proposed at Review-1.

## Research references

Selected references from the Review-1 presentation:

- Valizadegan et al. (2022), ExoMiner, Astrophysical Journal.
- Guerrero et al. (2021), TESS Objects of Interest Catalog, Astrophysical Journal Supplement Series.
- Osborn et al. (2020), rapid classification of TESS candidates with CNNs.
- Yu et al. (2019), automated triage and vetting of TESS candidates with deep learning.
- Hippke & Heller (2019), transit least squares.
- Hippke et al. (2019), Wotan time-series detrending.
- Raissi et al. (2019), physics-informed neural networks.
- Shallue & Vanderburg (2018), identifying exoplanets with deep learning.
- Ansdell et al. (2018), scientific domain knowledge for transit classification.
- Soboczenski et al. (2018), Bayesian deep learning for exoplanet atmospheric retrieval.
- Guo et al. (2017), calibration of modern neural networks.
- Gal & Ghahramani (2016), dropout as a Bayesian approximation.
- Ricker et al. (2015), TESS mission.
- Bryson et al. (2013), pixel-level centroid shifts for false-positive detection.
- Borucki et al. (2010), Kepler mission.
- Seager & Mallén-Ornelas (2003), transit parameter equations.
- Feng et al. (2025), exoplanet imaging via differentiable rendering.

Data resources: [MAST](https://mast.stsci.edu/) · [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).

## Team and guidance

Dr. D. Y. Patil College of Engineering and Innovation, Talegaon, Pune.

**Academic guide:** Dr. Alpana Adsul

**Team:** Udayan Dusane, Sarthak Chavan, Gourav Nikam, Atharv Gawade.

Receiving guidance and mentorship from members of the NASA OSDR AI/ML Working Group. ASTRO-VET is an academic project, not an official NASA project or endorsement.
