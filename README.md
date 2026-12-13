# Indian Sign Language Alphabet Recognition

Real-time ISL alphabet (A-Z) recognition from a webcam, using MediaPipe hand
landmarks (up to two hands) and a Random Forest classifier.

## How it works
webcam -> MediaPipe finds 21 points per hand -> normalise (wrist-relative, scaled)
-> classifier -> letter, with majority-vote smoothing to stop flicker

## Files
- collect.py - record your own samples (countdown-based, works for two-handed signs)
- features.py - shared landmark and normalisation code
- train.py - train and evaluate the model
- live.py - real-time prediction
- convert_dataset.py, cross_test.py - tools I used to test an external Kaggle dataset

## Setup
pip install opencv-python mediapipe scikit-learn numpy joblib
Download hand_landmarker.task from the MediaPipe hand landmarker model page
and place it in this folder.

## Usage
py collect.py   # record data
py train.py     # train model
py live.py      # run live

## Limitations
- Trained on one signer, so it may not generalise to other people
- Still alphabet signs only, no words or sentences
- A Kaggle ISL dataset was tested but excluded, since its signs did not match
  the ISLRTC reference