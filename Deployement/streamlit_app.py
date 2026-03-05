import streamlit as st
import eda
import prediction
import base64
import os

# Make the page wider 
st.set_page_config(
    page_title='Weather Image Classification',
    layout='wide',
    initial_sidebar_state='expanded',
    menu_items={
        'Get Help': 'https://www.linkedin.com/in/paras-patil-2901/',
        'Report a bug': "https://github.com/pratik2901/Weather_Image_Classification/issues",
        'About': "# Weather Image Classification App"
    }
)

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_png_as_page_bg(png_file):
    bin_str = get_base64_of_bin_file(png_file)
    page_bg_img = '''
    <style>
    .stApp {
        background-image: url("data:image/png;base64,%s");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    </style>
    ''' % bin_str
    st.markdown(page_bg_img, unsafe_allow_html=True)

try:
    # Use absolute path to find the image relative to this script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    bg_image_path = os.path.join(current_dir, 'background1.png')
    set_png_as_page_bg(bg_image_path)
except Exception as e:
    st.error(f"Could not load background image: {e}")

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    /* Overlay for better text readability */
    .stApp::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.4);
        z-index: -1;
    }

    h1, h2, h3, h4, h5, h6, p, span, div {
        color: #ffffff !important;
    }

    /* Glassmorphism Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    }

    .stButton>button {
        background: rgba(255, 255, 255, 0.2);
        color: white;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        padding: 10px 24px;
        font-weight: 600;
        backdrop-filter: blur(5px);
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        background: rgba(255, 255, 255, 0.3);
        transform: scale(1.02);
        border-color: rgba(255, 255, 255, 0.5);
    }
    
    .stSidebar {
        background-color: rgba(20, 20, 30, 0.9);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Navigation")
page = st.sidebar.radio('Select Page', ('EDA', 'Prediction'))

st.sidebar.markdown("---")
st.sidebar.info("This app classifies weather images into 4 categories: Cloudy, Rain, Shine, and Sunrise.")

if page == 'EDA':
    eda.run()
else:
    prediction.run()