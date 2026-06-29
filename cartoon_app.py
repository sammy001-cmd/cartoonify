import streamlit as st
import numpy as np
import cv2
import io
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from streamlit_image_comparison import image_comparison

# 1. Page Configuration
st.set_page_config(page_title="AI Cartoonizer", page_icon="🎨", layout="wide")

# --- PREMIUM CUSTOM CSS ---
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;900&display=swap');
    html, body, [class*="css"] { font-family: 'Poppins', sans-serif !important; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    
    .premium-title {
        background: -webkit-linear-gradient(45deg, #FF416C 0%, #FF4B2B 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 4em; font-weight: 900; margin-bottom: 0px; padding-bottom: 0px;
        letter-spacing: -1.5px; text-align: center;
    }
    .premium-subtitle { color: #888; font-size: 1.2em; margin-bottom: 40px; font-weight: 400; text-align: center; }
    
    [data-testid="stFileUploadDropzone"] {
        border: 2px dashed #FF4B2B !important; background-color: rgba(255, 75, 43, 0.02);
        border-radius: 15px; transition: all 0.3s ease-in-out;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        background-color: rgba(255, 75, 43, 0.08); box-shadow: 0 0 15px rgba(255, 75, 43, 0.2); transform: scale(1.01);
    }

    div.stDownloadButton > button:first-child {
        background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%); color: white;
        border: none; border-radius: 12px; font-weight: 700; box-shadow: 0 4px 15px rgba(56, 239, 125, 0.4);
        transition: all 0.3s ease-in-out; width: 100%; padding: 10px;
    }
    div.stDownloadButton > button:first-child:hover {
        transform: translateY(-2px); box-shadow: 0 8px 25px rgba(56, 239, 125, 0.6); color: white;
    }
    
    .badge-container { display: flex; gap: 10px; margin-top: 15px; flex-wrap: wrap; }
    .tech-badge {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white;
        padding: 6px 14px; border-radius: 20px; font-size: 0.8em; font-weight: 600; box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# --- ADVANCED CACHED ML MODEL ---
@st.cache_data(show_spinner=False)
def generate_cartoon(img_array, num_colors, blur_passes, edge_thickness):
    # Convert RGB to BGR for OpenCV processing
    cv_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # 1. Edge Detection (Adaptive Thresholding)
    # This creates the "hand-drawn ink" look much better than basic PIL edge finding
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255, 
        cv2.ADAPTIVE_THRESH_MEAN_C, 
        cv2.THRESH_BINARY, 
        blockSize=edge_thickness, 
        C=9
    )
    
    # 2. Color Smoothing (Bilateral Filter)
    # This magically blurs colors but keeps sharp borders intact
    color_img = cv_img
    for _ in range(blur_passes):
        color_img = cv2.bilateralFilter(color_img, d=9, sigmaColor=75, sigmaSpace=75)
        
    # 3. K-Means Color Quantization (The Comic Book Palette)
    data = np.float32(color_img).reshape((-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, label, center = cv2.kmeans(data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    quantized_img = center[label.flatten()].reshape(color_img.shape)
    
    # 4. Combine Ink Edges with Color Palette
    cartoon_bgr = cv2.bitwise_and(quantized_img, quantized_img, mask=edges)
    
    # Convert back to RGB for Streamlit/PIL
    cartoon_rgb = cv2.cvtColor(cartoon_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cartoon_rgb)

# --- UI: SIDEBAR SETTINGS ---
with st.sidebar:
    st.markdown("## ⚙️ Editor Tools")
    st.write("Tweak parameters to perfect your comic style. The image updates automatically!")
    
    st.markdown("---")
    num_colors = st.slider("🎨 Ink Colors", min_value=4, max_value=24, value=8, help="Fewer colors = Retro Comic.")
    blur_passes = st.slider("🖌️ Paint Smoothness", min_value=1, max_value=14, value=7, help="Increases the 'painted' effect.")
    edge_thickness = st.slider("✒️ Ink Line Detail", min_value=3, max_value=15, step=2, value=9, help="Lower = detailed. Higher = thick comic lines.")
    
    st.markdown("---")
    st.markdown("### Powered By")
    st.markdown("""
        <div class="badge-container">
            <span class="tech-badge">👁️ OpenCV</span>
            <span class="tech-badge">🧠 K-Means</span>
            <span class="tech-badge">🐍 Python</span>
        </div>
    """, unsafe_allow_html=True)

# --- UI: MAIN AREA ---
st.markdown("<h1 class='premium-title'>AI Cartoonizer</h1>", unsafe_allow_html=True)
st.markdown("<p class='premium-subtitle'>Transform photos into stunning comic-book art with real-time interactive tuning.</p>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Drop a selfie or landscape here...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Safely load and prep the image
    img = Image.open(uploaded_file).convert("RGB")
    img = ImageOps.exif_transpose(img)
    
    # Downscale for performance optimization
    img.thumbnail((600, 600))
    img_array = np.array(img)
    
    with st.spinner("🎨 Processing your interactive canvas..."):
        # The caching decorator ensures this only recalculates when sliders change
        final_cartoon = generate_cartoon(img_array, num_colors, blur_passes, edge_thickness)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # --- INTERACTIVE BEFORE/AFTER SLIDER ---
    image_comparison(
        img1=img,
        img2=final_cartoon,
        label1="Original Photo",
        label2="Cartoon Art",
        width=700,
        starting_position=50,
        show_labels=True,
        make_responsive=True,
        in_memory=True
    )
    
    # Download Button Logic
    buf = io.BytesIO()
    final_cartoon.save(buf, format="PNG")
    byte_im = buf.getvalue()
    
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            label=" Download High-Res Cartoon",
            data=byte_im,
            file_name="pro_cartoon_art.png",
            mime="image/png"
        )

# import streamlit as st
# import numpy as np
# import io
# from PIL import Image, ImageOps, ImageFilter, ImageChops
# from sklearn.cluster import KMeans

# # Set up the webpage layout to wide for a better editor feel
# st.set_page_config(page_title="AI Cartoonizer Pro", page_icon="🎨", layout="wide")

# # --- UI: SIDEBAR SETTINGS ---
# with st.sidebar:
#     st.markdown("## ⚙️ Editor Tools")
#     st.write("Tweak the ML settings to perfect your comic style.")
    
#     st.markdown("---")
#     num_colors = st.slider("Number of Ink Colors", min_value=2, max_value=24, value=12,
#                           help="Fewer colors = Retro Comic. More colors = Oil Painting.")
    
#     spatial_weight = st.slider("Detail Preservation", min_value=0.0, max_value=2.0, value=0.8, step=0.1, 
#                               help="Slide up to keep facial features intact. Slide down for abstract art.")
    
#     smoothness_passes = st.slider("Paint Smoothness", min_value=0, max_value=7, value=1, 
#                                  help="Melts textures into flat, smooth painted zones.")
    
#     add_edges = st.checkbox("Apply Dark Comic Outlines", value=True)
#     st.markdown("---")
#     st.caption("Powered by Scikit-Learn & K-Means")

# # --- UI: MAIN AREA ---
# st.title("🎨 AI Cartoonizer Pro")
# st.markdown("Transform your standard photos into stunning, sharp comic-book art using pure Machine Learning. No deep learning, no heavy GPUs.")

# # Frontend UI Controls
# st.markdown("### 1. Upload your photo")
# uploaded_file = st.file_uploader("Drop a selfie or landscape here...", type=["jpg", "jpeg", "png"])

# if uploaded_file is not None:
#     # 1. Open the image safely
#     img = Image.open(uploaded_file).convert("RGB")
    
#     # [BUG FIX] Rotate the image upright using hidden camera EXIF data
#     img = ImageOps.exif_transpose(img)
    
#     # 2. Downscale the image to keep processing fast on standard PCs
#     max_size = 400
#     img.thumbnail((max_size, max_size))
    
#     # 3. Pre-Processing: Iterative Smoothing
#     smoothed_img = img
#     if smoothness_passes > 0:
#         for _ in range(smoothness_passes):
#             smoothed_img = smoothed_img.filter(ImageFilter.MedianFilter(size=5))
    
#     st.markdown("### 2. Cartoonify")
    
#     # Create two columns to show before/after side-by-side with lots of space
#     col1, col2 = st.columns(2, gap="large")
    
#     with col1:
#         st.markdown("#### Original Photo")
#         st.image(img, use_container_width=True)
        
#         # Move the action button under the original photo
#         generate_button = st.button("🚀 Generate Cartoon Art", type="primary", use_container_width=True)
        
#     if generate_button:
#         with col2:
#             st.markdown("#### Your Cartoon Art")
#             with st.spinner("🎨 Drawing your cartoon... This takes a few seconds."):
                
#                 # --- THE ADVANCED MACHINE LEARNING PART ---
#                 img_np = np.array(smoothed_img)
#                 h, w, c = img_np.shape
                
#                 # Create grids representing the X and Y coordinates of every pixel
#                 y_coords, x_coords = np.mgrid[0:h, 0:w]
                
#                 # Normalize the coordinates to scale nicely with RGB values (0-255)
#                 y_scaled = (y_coords / h) * 255 * spatial_weight
#                 x_scaled = (x_coords / w) * 255 * spatial_weight
                
#                 # Flatten everything to feed into the algorithm
#                 rgb_flat = img_np.reshape(-1, 3)
#                 y_flat = y_scaled.reshape(-1, 1)
#                 x_flat = x_scaled.reshape(-1, 1)
                
#                 # Stack them together
#                 features = np.hstack((rgb_flat, y_flat, x_flat))
                
#                 # Apply grouping to find the dominant colors
#                 kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=4)
#                 labels = kmeans.fit_predict(features)
                
#                 # Map every pixel back to the closest color
#                 centers_rgb = kmeans.cluster_centers_[:, 0:3].astype("uint8")
#                 cartoon_pixels = centers_rgb[labels]
                
#                 # Reshape back to image
#                 cartoon_np = cartoon_pixels.reshape(h, w, c)
#                 cartoon_img = Image.fromarray(cartoon_np)
                
#                 # Make the color boundaries incredibly sharp and crisp
#                 cartoon_img = cartoon_img.filter(ImageFilter.UnsharpMask(radius=2, percent=150))
#                 # ----------------------------------
                
#                 # --- THE IMAGE PROCESSING PART (Refined Outlines) ---
#                 if add_edges:
#                     # Create a grayscale mask to find the borders
#                     gray = ImageOps.grayscale(smoothed_img)
#                     edges = gray.filter(ImageFilter.FIND_EDGES)
                    
#                     # Enhance edges without distorting the face structure
#                     edges = edges.filter(ImageFilter.EDGE_ENHANCE_MORE)
                    
#                     edges_np = np.array(edges)
                    
#                     # Threshold: Any faint gray edge becomes a pure solid line
#                     edges_np = np.where(edges_np > 25, 255, 0).astype('uint8')
#                     edges_img = Image.fromarray(edges_np)
                    
#                     # Invert so we have black lines on a white background
#                     edges_img = ImageOps.invert(edges_img).convert("RGB")
                    
#                     # Blend the dark ink edges over our color-blocked image
#                     cartoon_img = ImageChops.multiply(cartoon_img, edges_img)
                    
#                 # Show the final result!
#                 st.image(cartoon_img, use_container_width=True)
                
#                 # Convert the PIL image to bytes so the user can download it
#                 buf = io.BytesIO()
#                 cartoon_img.save(buf, format="PNG")
#                 byte_im = buf.getvalue()
                
#                 st.download_button(
#                     label="⬇️ Download High-Res Cartoon",
#                     data=byte_im,
#                     file_name="my_cartoon_art.png",
#                     mime="image/png",
#                     use_container_width=True
#                 )
                
#                 st.balloons() # Fun celebration!