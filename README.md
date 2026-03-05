# Weather Image Classification

This project is a deep learning application designed to classify weather conditions from images. It utilizes Convolutional Neural Networks (CNNs) and Transfer Learning (EfficientNetB0) to categorize images into four classes: **Cloudy, Rain, Shine, and Sunrise**.

The project includes scripts for data acquisition, preprocessing, model training, evaluation, and a Streamlit-based web application for deployment and Exploratory Data Analysis (EDA).

##  Project Structure

```
Weather_image_classification/
├── Deployement/
│   ├── eda.py                  # Script for Exploratory Data Analysis
│   ├── prediction.py           # Backend logic for prediction
│   ├── requirements_deploy.txt # Dependencies for the deployment app
│   └── streamlit_app.py        # Main Streamlit web application
├── Multi-class Weather Dataset/ # Dataset directory (downloaded via script)
├── best_weather_classifier_TL.keras # Best trained Transfer Learning model
├── best_weather_cnn.keras           # Best trained Simple CNN model
├── inference_weather_image_classifier.py # Script for inference on image URLs
├── weather_image_classifier.py       # Main script for training and evaluation
└── requirements.txt                  # Project dependencies
```

##  Features

- **Data Pipeline**: Automatic downloading from Kaggle, RGB conversion, and splitting into Train/Validation/Test sets.
- **Models**:
  - **Baseline CNN**: A custom Convolutional Neural Network.
  - **Transfer Learning**: EfficientNetB0 pre-trained on ImageNet.
- **Inference**: A dedicated script to predict weather conditions from image URLs.
- **Web Application**: A user-friendly Streamlit interface for:
  - **EDA**: Visualizing data distribution and samples.
  - **Prediction**: Uploading images to get real-time classification.

##  Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd Weather_image_classification
    ```

2.  **Create and Activate Virtual Environment:**
    It is recommended to use a virtual environment to manage dependencies.
    
    *   **Windows:**
        
        python -m venv venv
        .\venv\Scripts\activate
        
    *   **macOS/Linux:**
        
        python3 -m venv venv
        source venv/bin/activate
    

3.  **Install Dependencies:**
    Once the virtual environment is activated, install the required libraries:

    pip install -r requirements.txt

    # For the deployment app specifically:
    pip install -r Deployement/requirements_deploy.txt
   
    *Note: Key dependencies include `tensorflow`, `numpy`, `pandas`, `matplotlib`, `pillow`, `scikit-learn`, `kaggle`, and `streamlit`.*

##  Usage

### 1. Training the Models
To download the dataset and train both the Simple CNN and EfficientNetB0 models:

python weather_image_classifier.py

This script will:
- Download the dataset from Kaggle.
- Preprocess images.
- Train both models.
- Save the best models as `.keras` files.
- Print classification reports.

### 2. Running Inference
To predict the weather condition of an image from a URL:

python inference_weather_image_classifier.py

*You can modify the URL inside the script to test different images.*

### 3. Launching the Web App
To explore the data and use the graphical interface for predictions:
```bash
streamlit run Deployement/streamlit_app.py
```

##  Dataset
The project uses the [Multi-class Weather Dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset) from Kaggle.
- **Classes**: Cloudy, Rain, Shine, Sunrise.

##  Results
The models are evaluated based on accuracy and loss. The best performing model weights are saved automatically during training.
