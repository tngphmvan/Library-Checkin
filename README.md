
# Face login
Using RetinaFace and ArcFace for face detection and recognition.

## Prerequisite
This repo run in Python 3.9 and C++ for onnxruntime. You might use [Anaconda](https://www.anaconda.com/) to manage and install packages above.

## Usage
Install dependencies:

- conda:
    ```
    conda env create -f environment.yml 
    ```
- pip:

    you need install gcc before run bellow command
    ```
    pip install -r requirements.txt
    ```
Run:
```
python fast_api.py
```

Use can build docker image for this repo by running the following cmd:
```
DOCKER_BUILDKIT=1 docker build -t face_recognition -f Dockerfile .
```
You should make sure you can run the program before building docker image.

Run docker container:
```
docker run --rm -it -p 8000:8000 face_recognition
```