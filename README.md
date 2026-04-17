# 🌾 AI Crop Yield Prediction

A machine learning web application that predicts agricultural crop yield for Indian states based on farming inputs such as area, production, rainfall, fertilizer usage, crop type, season, and state.

---

## 📌 Features

- Predict crop yield from manual form inputs
- Batch prediction via CSV file upload
- Supports 54 crop types, 5 seasons, and 29 Indian states
- Yeo-Johnson power transformation for preprocessing
- REST API built with Flask
- Clean, responsive frontend (HTML/CSS)

---

## 🗂️ Project Structure

```
ai_yield_prediction/
├── app.py                        # Flask backend with prediction logic
├── agro_yield.pkl                # Trained model for CSV batch predictions
├── agros_yield.pkl               # Trained model for individual form predictions
├── yeo_johnson_transformer.pkl   # Preprocessing transformer
├── templates/
│   └── index2.html               # Frontend UI
└── static/                       # CSS and static assets
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/mayankydvv/ai_yield_prediction.git
cd ai_yield_prediction

# Install dependencies
pip install flask flask-cors pandas numpy scikit-learn joblib werkzeug
```

### Run the App

```bash
python app.py
```

Then open your browser and go to `http://127.0.0.1:5000`.

---

## 🔧 Usage

### Option 1 — Manual Input

Fill in the form on the web UI with:

| Field | Description |
|---|---|
| Area | Cultivated area (in hectares) |
| Production | Total production (in tonnes) |
| Annual Rainfall | Annual rainfall (in mm) |
| Fertilizer | Fertilizer used (in kg/ha) |
| Crop Type | Select from 54 supported crops |
| Season | Kharif, Rabi, Summer, Whole Year, or Winter |
| State | Select from 29 Indian states |

Click **Predict** to get the estimated yield.

### Option 2 — CSV Upload

Upload a CSV file with the appropriate columns (matching the training data format) to get batch predictions for multiple records at once.

---

## 📡 API Reference

### `POST /predict`

**Individual prediction (JSON body):**

```json
{
  "area": 1500,
  "production": 3200,
  "annual_rainfall": 900,
  "fertilizer": 120,
  "crop_type": "Wheat",
  "season": "Rabi ",
  "state": "Punjab"
}
```

**Response:**

```json
{
  "predicted_yield": [2.134]
}
```

**Batch prediction (multipart form-data):**

Upload a file with the key `file` containing a CSV with pre-processed feature columns.

---

## 🧠 Model Details

- Two trained models are used:
  - `agros_yield.pkl` — used for individual/form-based predictions (applies Yeo-Johnson transformation)
  - `agro_yield.pkl` — used for CSV batch predictions
- Categorical features (State, Season, Crop) are one-hot encoded
- Numerical features are normalized using a Yeo-Johnson power transformer (`yeo_johnson_transformer.pkl`)

---

## 🌍 Supported Inputs

<details>
<summary><strong>Crops (54)</strong></summary>

Arhar/Tur, Bajra, Banana, Barley, Black pepper, Cardamom, Cashewnut, Castor seed, Coconut, Coriander, Cotton(lint), Cowpea(Lobia), Dry chillies, Garlic, Ginger, Gram, Groundnut, Guar seed, Horse-gram, Jowar, Jute, Khesari, Linseed, Maize, Masoor, Mesta, Moong(Green Gram), Moth, Niger seed, Oilseeds total, Onion, Other Rabi pulses, Other Cereals, Other Kharif pulses, Other Summer Pulses, Peas & beans (Pulses), Potato, Ragi, Rapeseed & Mustard, Rice, Safflower, Sannhamp, Sesamum, Small millets, Soyabean, Sugarcane, Sunflower, Sweet potato, Tapioca, Tobacco, Turmeric, Urad, Wheat, other oilseeds

</details>

<details>
<summary><strong>States (29)</strong></summary>

Arunachal Pradesh, Assam, Bihar, Chhattisgarh, Delhi, Goa, Gujarat, Haryana, Himachal Pradesh, Jammu and Kashmir, Jharkhand, Karnataka, Kerala, Madhya Pradesh, Maharashtra, Manipur, Meghalaya, Mizoram, Nagaland, Odisha, Puducherry, Punjab, Sikkim, Tamil Nadu, Telangana, Tripura, Uttar Pradesh, Uttarakhand, West Bengal

</details>

<details>
<summary><strong>Seasons (5)</strong></summary>

Kharif, Rabi, Summer, Whole Year, Winter

</details>

---

## 🛠️ Tech Stack

- **Backend:** Python, Flask, Flask-CORS
- **ML/Data:** scikit-learn, pandas, NumPy, joblib
- **Frontend:** HTML, CSS
- **File Handling:** Werkzeug

---

## 📄 License

This project is open-source. Feel free to fork, modify, and use it for educational or research purposes.
