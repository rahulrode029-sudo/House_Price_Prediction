import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel,Field

app = FastAPI()

model = joblib.load("house_model.joblib")

feature = joblib.load("house_model_columns.joblib")

class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income in block group")
    HouseAge: float = Field(gt=0, description="Median house age in block group")
    AveRooms: float = Field(gt=0, description="Average number of rooms per household")
    AveBedrms: float = Field(gt=0, description="Average number of bedrooms per household")
    AverageOccup: float = Field(gt=0, description="Average number of occupants per household")
    Population: float = Field(gt=0, description="Block group population")
    Latitude: float = Field(ge=32, description="Block group latitude")
    Longitude: float = Field(ge=125, description="Block group longitude")
    
@app.get("/")
def home():
    return{
        "message":"Welcome to the House Price Prediction",
        "status":"running",
        "endpoint":"send a POST request to /predict"
              
    }
    
@app.post("/health")
def health():
    return{
        "status":"running",
        "model":"Random Forest Regressor",
        "features":feature,
        "avg_error":"$39,000",
        
    }
    
@app.post("/predict")
def prediction(house: HouseFeatures):
    try :
        input_data = pd.DataFrame([{
        "MedInc":house.MedInc,
        "HouseAge":house.HouseAge,
        "AveRooms":house.AveRooms,
        "AveBedrms":house.AveBedrms,
        "Population":house.Population,
        "AveOccup":house.AverageOccup,
        "Latitude":house.Latitude,
        "Longitude":house.Longitude,
    }])
        
        predicted = model.predict(input_data)[0]
        price_used = predicted * 100000
        
        return{
            "predicted_price":f"${price_used:,.0f}",
            "predicted_price_short":f"${predicted:,.2f} hundred thousands",
            "confidence_range":f"${price_used *0.9 -39000:,.0f} to ${price_used *1.1 +39000:,.0f}"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail= f"prediction failed: {str(e)}")
    