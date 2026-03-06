from fastapi import FastAPI , Request , Response
import pickle
import pandas as pd
from pydantic import BaseModel

app = FastAPI() #modelimi yapacak app bu


with open ("diabetes_model.pkl","rb") as f:
    saved_model=pickle.load(f)
    model=saved_model["model"]
    scaler=saved_model["scaler"]


@app.get("test")
async def test():
    return Response ("hello hasan")
