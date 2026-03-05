import streamlit as st 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from PIL import Image

def run():
    # Create a title
    st.title('📊 Exploratory Data Analysis')
    st.markdown("---")

    # Define dataset path
    base_path = "Multi-class Weather Dataset"
    if not os.path.exists(base_path):
        base_path = "../Multi-class Weather Dataset"
    
    if not os.path.exists(base_path):
        st.error(f"Dataset not found at {base_path}. Please ensure the dataset is available.")
        return

    # Background Section with Expander
    with st.expander("ℹ️  Project Background", expanded=False):
        st.markdown("""
        ### Weather Classification Context
        Weather classification using images is a challenging computer vision task that involves recognizing visual patterns from environmental features. This project uses a CNN-based model trained on four classes:
        
        *   **☁️ Cloudy**
        *   **🌧️ Rain**
        *   **☀️ Shine**
        *   **🌅 Sunrise**

        **Why it matters:**
        Rapid weather changes impact transportation, agriculture, and daily planning. Accurate weather classification helps in better forecasting and public preparedness, especially in remote areas with minimal infrastructure.
        """)

    classes = ['Cloudy', 'Rain', 'Shine', 'Sunrise']

    # Section: Sample Images
    st.subheader('🖼️ Sample Images')
    st.markdown("Here are random samples from each weather category in the dataset.")

    cols = st.columns(4)
    for i, class_name in enumerate(classes):
        class_path = os.path.join(base_path, class_name)
        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if images:
                img_name = random.choice(images)
                img_path = os.path.join(class_path, img_name)
                try:
                    img = Image.open(img_path)
                    with cols[i]:
                        st.image(img, caption=f'{class_name}', use_container_width=True)
                except Exception as e:
                    st.error(f"Error loading image for {class_name}: {e}")
        else:
            with cols[i]:
                st.warning(f"Folder not found: {class_name}")

    st.markdown("---")

    # Section: Images Distribution
    st.subheader('📊 Class Distribution')
    
    data = []
    total_images = 0
    for class_name in classes:
        class_path = os.path.join(base_path, class_name)
        count = 0
        if os.path.exists(class_path):
             count = len([f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        data.append([class_name, count])
        total_images += count
    
    df = pd.DataFrame(data, columns=['Class', 'Count'])
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.bar_chart(df.set_index('Class'), color="#4CAF50")
    
    with col2:
        st.info(f"""
        **Dataset Statistics**
        
        *   **Total Images:** {total_images}
        *   **Classes:** {len(classes)}
        
        The dataset is relatively balanced, ensuring the model learns features from all weather types effectively.
        """)

    st.markdown("---")

    # Section: RGB Color Histogram
    st.subheader('🎨 Color Analysis (RGB Histograms)')
    st.markdown("Analyzing the color distribution can reveal distinctive features for each weather type (e.g., Sunrise has more Red).")

    cols = st.columns(2)
    
    for i, class_name in enumerate(classes):
        class_path = os.path.join(base_path, class_name)
        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if images:
                img_name = random.choice(images)
                img_path = os.path.join(class_path, img_name)
                try:
                    img = Image.open(img_path)
                    img_array = np.array(img)
                    
                    fig, ax = plt.subplots(figsize=(6, 3))
                    # Set dark background for plot to match theme
                    fig.patch.set_facecolor('#2d2d44')
                    ax.set_facecolor('#2d2d44')
                    
                    colors_list = ('red', 'green', 'blue')
                    
                    if len(img_array.shape) == 2:
                        histogram, bin_edges = np.histogram(img_array, bins=256, range=(0, 256))
                        ax.plot(bin_edges[0:-1], histogram, color='white')
                    else:
                        for channel_id, color in enumerate(colors_list):
                            histogram, bin_edges = np.histogram(
                                img_array[:, :, channel_id], bins=256, range=(0, 256)
                            )
                            ax.plot(bin_edges[0:-1], histogram, color=color, alpha=0.8)
                    
                    ax.set_title(f'{class_name} Histogram', color='white')
                    ax.tick_params(axis='x', colors='white')
                    ax.tick_params(axis='y', colors='white')
                    ax.spines['bottom'].set_color('white')
                    ax.spines['left'].set_color('white')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    
                    # Use modulo to place in 2 columns
                    with cols[i % 2]:
                        st.pyplot(fig)
                        plt.close(fig)
                except Exception as e:
                    st.error(f"Error processing histogram for {class_name}: {e}")

if __name__ == '__main__':
    run()