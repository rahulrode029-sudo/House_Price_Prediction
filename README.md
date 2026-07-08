# House Price Prediction API 🏡

A FastAPI-based REST API that predicts house prices using a trained machine learning model on the California Housing dataset.

## Features
- FastAPI backend with automatic interactive docs (`/docs`)
- Pydantic-based request validation
- Pre-trained regression model (loaded via `joblib`)
- Simple `/predict` endpoint for real-time predictions

## Tech Stack
- Python 3.12
- FastAPI
- Pydantic v2
- Uvicorn
- scikit-learn / joblib
- pandas

## Project Structure
## Input Features
The model expects the following features (based on the California Housing dataset):

| Feature      | Description                          |
|--------------|---------------------------------------|
| MedInc       | Median income in block group          |
| HouseAge     | Median house age in block group       |
| AveRooms     | Average number of rooms per household |
| AveBedrms    | Average number of bedrooms per household |
| Population   | Block group population                |
| AveOccup     | Average household occupancy           |
| Latitude     | Block group latitude                  |
| Longitude    | Block group longitude                 |

## Setup & Installation

1. Clone the repository
```bash
git clone https://github.com/<your-username>/house-price-prediction.git
cd house-price-prediction
```

2. Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Run the server
```bash
uvicorn main:app --reload
```

5. Open your browser at:
6. ## Example Request

**POST** `/predict`

```json
{
  "MedInc": 8.3252,
  "HouseAge": 41,
  "AveRooms": 6.98,
  "AveBedrms": 1.02,
  "Population": 322,
  "AveOccup": 2.55,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

**Response**
```json
{
  "predicted_price": 452600.0
}
```

## License
This project is open source and available under the MIT License.
