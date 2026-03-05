#import library
import pandas as pd
import numpy as np
import streamlit as st
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow_hub.keras_layer import KerasLayer 
from tensorflow.keras.applications.efficientnet import preprocess_input
import tensorflow as tf
from tensorflow.keras.models import load_model

#load model
def run():
    st.title("🔮 Weather Prediction")
    st.markdown("""
    <div class="glass-card">
        <h3>Upload Image</h3>
        <p>Upload an image of the sky or weather to classify it.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

    model = load_model("best_weather_classifier_TL.keras", custom_objects={'KerasLayer': KerasLayer})
    target_size=(224, 224)

    def import_and_predict(image_data, model):
        # Load image and resize to target size
        image = load_img(image_data, target_size=target_size)
        # Convert image to array
        img_array = img_to_array(image)
        # Preprocess image for EfficientNet
        img_array = preprocess_input(img_array)
        # Expand dims to create batch of 1
        img_array = np.expand_dims(img_array, axis=0)

         # Predict
        preds = model.predict(img_array)
        return preds[0]

    if file is None:
        pass
    else:
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.image(file, caption="Uploaded Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            with st.spinner('Analyzing image...'):
                predictions = import_and_predict(file, model)
                class_labels = ['Cloudy', 'Rain', 'Shine', 'Sunrise']
                predicted_class_index = np.argmax(predictions)
                predicted_class = class_labels[predicted_class_index]
                confidence = predictions[predicted_class_index]
                
                # Custom HTML for result card
                st.markdown(f"""
                <div class="glass-card">
                    <h2 style="text-align: center; margin-bottom: 0;">{predicted_class}</h2>
                    <p style="text-align: center; font-size: 1.2rem; opacity: 0.8;">Confidence: {confidence:.1%}</p>
                    <div style="background-color: rgba(255,255,255,0.2); border-radius: 10px; height: 10px; width: 100%; margin-top: 10px;">
                        <div style="background-color: #4CAF50; border-radius: 10px; height: 100%; width: {confidence*100}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Probability Distribution
                st.markdown('<div class="glass-card"><h4>Probability Distribution</h4>', unsafe_allow_html=True)
                prob_df = pd.DataFrame({
                    'Weather Condition': class_labels,
                    'Probability': predictions
                })
                st.bar_chart(prob_df.set_index('Weather Condition'), color="#ffffff")
                st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    run()