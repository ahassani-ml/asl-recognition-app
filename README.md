# ASL recognition app

Flask web app that reads American Sign Language letters from a webcam. The browser sends a frame, MediaPipe finds the hand, and a TensorFlow model returns the letter (A to Z, or space) with a confidence score.

![App preview](1.png)

## Model

The network takes two inputs: the cropped hand image (300×300, through ResNet50) and the 63 coordinates of the hand landmarks found by MediaPipe. It has 27 classes and 24.3 million parameters.

It reached 99.9% accuracy on 16,129 validation images. Those images come from the same source as the training images, so expect lower accuracy with other people, cameras and lighting.

## Run it

The model file (292 MB) is stored with [Git LFS](https://git-lfs.com), so install that before cloning.

```bash
git lfs install
git clone https://github.com/ahassani-ml/asl-recognition-app.git
cd asl-recognition-app
pip install tensorflow opencv-python mediapipe flask pillow numpy
```

The app runs over HTTPS and expects a certificate in this folder. For local use, create one yourself:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 -subj "/CN=localhost"
python app.py
```

Open https://localhost:5000 and accept the browser's warning about the self-signed certificate. The app listens on your whole network in debug mode, so don't run it on a public server as it is.

## API

`POST /predict` takes JSON with a base64-encoded `image` and returns:

```json
{"label": "A", "confidence": 0.99}
```

## Known issues

- `app.py` loads `.final_hand_gesture_model.keras`, with a dot in front, but the file has no dot. Remove the dot on line 13 or the app won't start.
- Z and space are swapped in `decode_label`: the model's output 25 is space and 26 is Z.
- The landmarks were standardised for training but are not in the app, which lowers confidence slightly.

## License

All rights reserved, see [LICENCE](LICENCE).
