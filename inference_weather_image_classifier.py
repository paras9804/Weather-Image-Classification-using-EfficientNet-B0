# Import Library

import numpy as np # For data processing
import tensorflow as tf # Main framework for deep learning, CNN, and neural network model computation
from tensorflow.keras.models import load_model # To load the model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import requests # Allows use of URL
from PIL import Image # For reading images
from io import BytesIO

# Check TensorFlow version
print(tf.__version__)


# Model Loading Process
model = load_model("best_weather_classifier_TL.keras")


# Define class order {'Cloudy': 0, 'Rain': 1, 'Shine': 2, 'Sunrise': 3}
class_labels = ['Cloudy', 'Rain', 'Shine', 'Sunrise']


# Function to preprocess image according to Transfer Learning requirements
def preprocess_image(img, target_size=(224, 224)): # Target size resized according to Transfer Learning needs
    img = img.resize(target_size)
    img_array = image.img_to_array(img)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)  # As required by EfficientNet
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


# Function to process image prediction based on url
def predict_from_url(url):
    response = requests.get(url)
    img = Image.open(BytesIO(response.content)).convert("RGB")

    processed_img = preprocess_image(img)
    preds = model.predict(processed_img)
    predicted_class = np.argmax(preds, axis=-1)[0]

    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predicted: {class_labels[predicted_class]}")
    plt.show()

    print(f'Predicted class probability values: {preds}')
    print(f'The predicted class for this image is: {class_labels[predicted_class]}')

    return


# Prediction using data from URL
predict_from_url("https://img.freepik.com/free-photo/grassy-field-with-leafless-trees-distance-cloudy-sky-background_181624-4535.jpg?semt=ais_hybrid&w=740&q=80")


