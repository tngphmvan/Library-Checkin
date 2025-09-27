import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form

from config import *
from utils import Pipeline

pipeline = Pipeline(**cfg)

app = FastAPI()

def read_img(image_data):
    np_array = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    return img

@app.post('/check')
async def check(img: UploadFile = File(...)): 
    img = read_img(await img.read())

    userID, _, _ = pipeline.check_face(img)
    name, id = ('', '') if len(userID) == 0 else userID[0].split('_')
    
    return {'code': id, 'name': name}

@app.post('/addnew')
async def addNewFace(code: str = Form(...), name: str = Form(...), img: UploadFile = File(...)):
    try:
        img = read_img(await img.read())

        userID = f'{name}_{code}'

        pipeline.add_new_face(userID, img)

        return {'mess': 'success'}
    except Exception as e:
        print(e)
        return {'mess': 'fail'}
    
@app.post('/reload')
def reloadData():
    try:
        pipeline.reload()

        return {'mess': 'success'}
    except:
        return {'mess': 'fail'}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Choose option')
    parser.add_argument('-p', '--port', type=int, default=8000)
    parser.add_argument('-ht', '--host', type=str, default="0.0.0.0")
    args = parser.parse_args()

    port = args.port
    host = args.host
    uvicorn.run(app, host=host, port=port)
