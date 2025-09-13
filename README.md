##Drowsiness Detection Using VGG16 and OpenCV##
###Overview###

This project implements a real-time drowsiness detection system using deep learning techniques and computer vision. The system leverages a pre-trained VGG16 convolutional neural network as a backbone to extract features from video frames and classifies the state of a person as either "Drowsy" or "Awake." It is designed primarily for driver safety applications, where alerting a drowsy driver can help prevent accidents. The system processes video input from either a webcam or a pre-recorded video file and displays the prediction on each frame with a color-coded label.

Methodology

The model uses transfer learning with VGG16, where all convolutional layers of the pre-trained network are frozen to retain learned features from ImageNet. On top of the base model, custom fully connected layers are added, including a dense layer with 256 neurons, a dropout layer to prevent overfitting, and a softmax output layer for binary classification. Each video frame is preprocessed by resizing, normalizing, and converting from BGR to RGB format before being passed into the model. Predictions are made in real-time, and a threshold probability determines whether the state is labeled as "Drowsy" or "Awake."

Usage

To use this system, run the Python script drowsiness_vgg16.py. The script supports both webcam input and local video files. Each frame is analyzed and displayed with an overlaid label indicating the predicted state and confidence score. Users can adjust the probability threshold to tune the sensitivity of drowsiness detection. This repository is ideal for researchers, developers, and hobbyists looking to build driver monitoring systems or explore real-time video classification using deep learning.
