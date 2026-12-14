# GNSS Signal Intelligence

An end-to-end GNSS receiver telemetry analysis and interference
scenario classification system using Machine Learning,
Deep Learning, PostgreSQL, FastAPI and Streamlit.

## Project Highlights

- Processed 45,039 original RF observations.
- Generated 44,628 fused GNSS observations.
- Analysed 24 recordings across 23 scenario groups.
- Extracted 190 statistical and spectral features.
- Generated 1,430 time-series windows.
- Loaded and validated 47,578 PostgreSQL records.
- Trained three ML models and a 1D CNN.
- Accelerated deep learning training using Apple MPS.
- Developed REST API endpoints and an interactive dashboard.
- Automated the complete pipeline with 18 passing tests.

## Architecture

```mermaid
flowchart TD
    A[GNSS Receiver Data] --> B[Preprocessing]
    B --> C[Feature Engineering]
    C --> D[PostgreSQL ETL]
    C --> E[Machine Learning]
    C --> F[Deep Learning]
    E --> G[Model Evaluation]
    F --> G
    E --> H[FastAPI]
    F --> H
    H --> I[Streamlit Dashboard]
    D --> I
    G --> I
    G --> J[Automated Testing]
```

## Interference Categories

- Jamming
- Spoofing
- Meaconing
- Combined jamming and spoofing

## Signal Processing

- Automatic gain control analysis
- Receiver noise analysis
- I/Q magnitude and offset analysis
- Statistical feature extraction
- RMS and peak-to-peak analysis
- Spectral energy estimation
- Dominant frequency estimation
- Time-series segmentation

Spectral features are calculated from low-rate receiver
telemetry rather than raw RF waveform samples.

## Model Performance

| Model | Validation F1 | Test Accuracy | Balanced Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|
| Gradient Boosting | 71.43% | 52.60% | 62.87% | 52.35% |
| 1D CNN | 76.73% | 46.88% | 65.49% | 49.93% |

Models were evaluated on independent scenario groups.

### Model Comparison

![Model Comparison](reports/model_comparison.png)

### Confusion Matrices

![Confusion Matrices](reports/confusion_matrices.png)

### CNN Training Curves

![CNN Training Curves](reports/cnn_training_curves.png)

## Technology Stack

Python, NumPy, Pandas, SciPy, Scikit-learn, PyTorch,
PostgreSQL, SQLAlchemy, Psycopg, FastAPI, Streamlit,
Plotly, Matplotlib, Seaborn, Pytest, Make and Git.

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a PostgreSQL database named gnss_intelligence.

Copy .env.example to .env and configure your database
credentials.

Execute the SQL schema and index files.

Place the original dataset in data/raw using the
directory structure required by the ingestion module.

## Pipeline Execution

```bash
make pipeline
```

## API Server

```bash
make api
```

API documentation: http://localhost:8000/docs

## Interactive Dashboard

```bash
make dashboard
```

Dashboard: http://localhost:8501

## Automated Testing

```bash
make test
```

18 automated tests successfully passed.

## Limitations

- Limited independent scenario groups.
- No verified normal-signal class.
- Scenario-level labels rather than verified per-sample labels.
- Limited generalisation to unseen interference scenarios.
- RINEX SNR anomalies require further investigation.
- Navigation uncertainty outliers require validation.
- Model probabilities have not been independently calibrated.

This system is a research prototype, not a production-ready
or safety-critical GNSS interference detection system.

## Data Availability

Raw datasets and model binaries are excluded from Git.
Original dataset attribution and licensing must be verified
before redistribution.

## Author

Yogavanan Anandhan

Electronics and Communication Engineering |
Data Science | Signal Processing | Machine Learning