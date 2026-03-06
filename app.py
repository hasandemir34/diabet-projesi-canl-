from fastapi import FastAPI , Request , Response
import pickle
import pandas as pd
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse


app = FastAPI() #modelimi yapacak app bu


#templates tanımlamamız koda göstermemiz lazım yeriyle beraber
templates = Jinja2Templates(directory="templates")


with open ("diabetes_model.pkl","rb") as f:
    saved_model=pickle.load(f)
    model=saved_model["model"]
    scaler=saved_model["scaler"]

class DiabetFeatures(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})



@app.post("/predict")
async  def predict(features: DiabetFeatures):#yukardaki classdan gelen verileri post etmiş oluyorum
    input_data=pd.DataFrame([features.model_dump()]) #bunun ile gelen verileri yine tablo halinde almış oluyorum.
    print((input_data))                              #ve geriye sadece bu verileri modele vermek kalıyor aga


    input_scaled=scaler.transform(input_data)
                    #girilen verileri scale etmem lazımki doğru sonucu alalım.
    prediction=model.predict(input_scaled) #scale edilen veri verildi ve sonucuna bakıcaz şimdi

    final_result = int(prediction[0])

    return {
        "prediction_code": final_result,
        "result": "Diyabet Pozitif" if final_result == 1 else "Diyabet Negatif"
    }