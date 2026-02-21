from fastapi import FastAPI,Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from sklearn.ensemble import RandomForestClassifier
import pickle,ast
import numpy as np

app = FastAPI()

with open('forest_images.txt','r') as file:
    images = ast.literal_eval(file.read())

with open('models/model.pkl','rb') as files:
    model = pickle.load(files)

template = Jinja2Templates(directory='templates')

@app.get("/",response_class=HTMLResponse)
def forest_cover_page(request:Request):
    
    return template.TemplateResponse("Forest_cover.html",{"request":request,'Title':'Forest Cover Page'})
@app.post("/Forest_prediction")
async def Forest_prediction(request:Request):
    data = await request.json()

    # data= np.array([data]).reshape(1,-1)
    # print(data)

    data=[int(x.strip()) for x in data.split(",")]


    result =model.predict([data])[0]
    forest_name=list(images.keys())[result-1]
    forest_img =list(images.values())[result-1]
    print(forest_img)

    return {'result':[forest_name,forest_img]}



