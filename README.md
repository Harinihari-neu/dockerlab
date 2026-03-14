# Docker Labs: Lab 2 — Dockerized ML Application with Multi-Stage Build & Docker Compose

## Overview

This lab demonstrates how to containerize a full machine learning pipeline using Docker. The pipeline consists of two stages:
1. **Model Training** — Train a neural network and save it as a `.keras` file
2. **Model Serving** — Load the saved model and serve predictions via a Flask web application

The lab is implemented in two ways:
- **Approach A** — Multi-stage Dockerfile (single image, two build stages)
- **Approach B** — Docker Compose (two separate containers communicating via a shared volume)

---

## What We Changed from the Original Lab

The original lab used the **Iris dataset** (3-class classification, 4 features) with a simple neural network and a Flask UI that displayed flower images. We made the following changes:

| Aspect | Original Lab | Our Implementation |
|---|---|---|
| **Dataset** | Iris (sklearn) — 4 features, 3 classes | Breast Cancer (sklearn) — 30 features, 2 classes |
| **Task Type** | Multi-class classification | Binary classification |
| **Output Layer** | Dense(3, softmax) | Dense(1, sigmoid) |
| **Loss Function** | sparse_categorical_crossentropy | binary_crossentropy |
| **Model Depth** | 1 hidden layer (Dense 8) | 2 hidden layers (Dense 64 → Dense 32) |
| **Prediction Logic** | argmax over 3 outputs | Threshold at 0.5 on sigmoid output |
| **Flask Response** | predicted_class only | predicted_class + confidence % |
| **UI** | 4 input fields, flower images | 30 input fields, risk badge + confidence score |
| **UI Styling** | Cyber glassmorphism (Iris-themed) | Cyber glassmorphism (Cancer diagnosis-themed) |
| **Sample Fill** | Not present |  One-click sample fill for testing |

---

## Project Structure

```
lab_04/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── src/
    ├── main.py
    ├── model_training.py
    ├── templates/
    │   └── predict.html
    └── statics/
```

---

## Tech Stack

- **Python 3.10**
- **TensorFlow 2.15.0** — Neural network training and inference
- **Scikit-learn** — Dataset loading, train/test split, StandardScaler
- **Keras** — Model building and saving (`.keras` format)
- **Flask** — REST API and HTML template serving
- **Docker** — Containerization (multi-stage build)
- **Docker Compose** — Multi-container orchestration

---

## Dataset

**Breast Cancer Wisconsin Dataset** (built into `sklearn.datasets`)

- **Samples:** 569
- **Features:** 30 numeric features (mean, standard error, and worst values of 10 cell nucleus measurements)
- **Classes:** Malignant (0), Benign (1)
- **Task:** Binary classification

---

## Model Architecture

```
Input Layer  →  30 features (StandardScaler normalized)
Hidden Layer 1  →  Dense(64, activation='relu')
Hidden Layer 2  →  Dense(32, activation='relu')
Output Layer  →  Dense(1, activation='sigmoid')

Optimizer : Adam
Loss      : Binary Crossentropy
Epochs    : 50
```

---

## Approach A — Multi-Stage Dockerfile

### How it works

The Dockerfile has two stages:

**Stage 1 (`model_training`)** — Installs dependencies, runs `model_training.py`, and produces `my_model.keras`

**Stage 2 (`serving`)** — Copies `my_model.keras` from Stage 1, installs dependencies, copies Flask app and templates, and starts the server

The key Docker instruction that connects the two stages:
```dockerfile
COPY --from=model_training /app/my_model.keras /app/
```
This means the trained model never needs to be saved to the host machine — it is passed between build stages entirely within Docker.

### Commands

```bash
# Build the image (trains the model during build)
docker build -t breast-cancer-app .

# Run the container
docker run -p 4000:4000 breast-cancer-app
```

### Access the app
```
http://localhost:4000/predict
```

---

## Approach B — Docker Compose

### How it works

Two services are defined in `docker-compose.yml`:

**Service 1: `model-training`**
- Uses `python:3.10-slim` base image
- Mounts `./src` and `requirements.txt` as volumes
- Trains the model and copies `my_model.keras` to the shared `model_exchange` volume

**Service 2: `serving`**
- Also uses `python:3.10-slim`
- Has `depends_on` with `condition: service_completed_successfully` — waits for training to fully finish
- Copies `my_model.keras` from the shared volume and starts the Flask server

The shared volume `model_exchange` acts as the bridge between the two containers.

### Commands

```bash
# Start both services (training runs first, then serving)
docker-compose up

# Stop all services
docker-compose down

# Stop and remove the shared volume
docker-compose down -v
```

### Access the app
```
http://localhost:4000/predict
```

---

## Flask API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/predict` | Renders the prediction UI |
| POST | `/predict` | Accepts 30 form fields, returns JSON prediction |

### Sample POST Response
```json
{
  "predicted_class": "Benign",
  "confidence": 97.43
}
```

---

## Web UI Features

- 30 input fields grouped into **Mean**, **Standard Error**, and **Worst** feature sections
- **⚡ Fill Sample (Benign)** button — auto-fills all 30 fields with a real dataset sample for quick testing
- Color-coded result card:
  - ✅ Green badge → **Benign (Low Risk)**
  - ⚠️ Red badge → **Malignant (High Risk)**
- Displays **confidence percentage** alongside the prediction
- Loading spinner on the Analyze button during API call

---

## Key Docker Concepts Demonstrated

| Concept | Where Used |
|---|---|
| Multi-stage build | Dockerfile — Stage 1 trains, Stage 2 serves |
| Named volumes | Docker Compose — `model_exchange` shared between services |
| `depends_on` with condition | Ensures serving only starts after training succeeds |
| `COPY --from` | Passes model artifact between build stages |
| Port mapping | `-p 4000:4000` maps host to container port |
| Volume mounts | Source code mounted without rebuilding image |

---

## Troubleshooting

**`ERR_CONNECTION_REFUSED` on `localhost:80`**
Flask runs on port 4000 inside the container. Use `-p 4000:4000` and navigate to `http://localhost:4000/predict`.

**`service_completed_successfully` error in older Docker versions**
Upgrade Docker Desktop to the latest version — this condition was introduced in Docker Compose v2.

**TensorFlow install is slow**
Expected — TensorFlow is ~500MB. The first build will take several minutes.