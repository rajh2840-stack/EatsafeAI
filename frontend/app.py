import streamlit as st
import requests
import json
import time
from PIL import Image
import io

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="EatSafe AI",
    page_icon="🍏",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🍏 EatSafe AI - Food Health Analyzer")
st.markdown("### Analyze the health quality of your food products")

if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None
if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None
if 'openai_api_key' not in st.session_state:
    st.session_state.openai_api_key = ""


def call_analyze_api(file, product_name):
    try:
        files = {'file': (file.name, file.getvalue(), file.type)}
        data = {'product_name': product_name}
        
        # Include API key if available
        if st.session_state.openai_api_key:
            data['openai_api_key'] = st.session_state.openai_api_key
            
        response = requests.post(
            f"{API_BASE_URL}/analyze-product",
            files=files,
            data=data,
            timeout=60
        )
        return response
    except requests.exceptions.ConnectionError:
        return None
    except Exception as e:
        st.error(f"API Error: {str(e)}")
        return None


def check_api_health():
    try:
        response = requests.get(f"{API_BASE_URL}/", timeout=5)
        return response.status_code == 200
    except:
        return False


def get_score_color(score):
    if score >= 70:
        return "green"
    elif score >= 40:
        return "orange"
    else:
        return "red"


def get_classification_emoji(classification):
    if classification == "Healthy":
        return "✅"
    elif classification == "Moderate":
        return "⚠️"
    else:
        return "❌"


with st.sidebar:
    st.header("About EatSafe AI")
    st.write("""
    EatSafe AI analyzes food product images to provide:
    
    - **Health Score** (0-100)
    - **Classification** (Healthy/Moderate/Unhealthy)
    - **Nutritional Breakdown**
    - **Personalized Recommendations**
    - **AI-powered Insights**
    """)

    st.divider()
    
    st.subheader("🔑 AI Configuration")
    
    with st.expander("OpenAI API Settings", expanded=False):
        api_key = st.text_input(
            "Enter OpenAI API Key",
            type="password",
            value=st.session_state.openai_api_key,
            help="Enter your OpenAI API key to enable AI-powered health insights. Get your key from platform.openai.com",
            placeholder="sk-..."
        )
        
        if api_key != st.session_state.openai_api_key:
            st.session_state.openai_api_key = api_key
            if api_key:
                st.success("API key saved!")
                st.rerun()
        
        if api_key:
            st.info("✅ AI insights enabled")
        else:
            st.warning("⚠️ AI insights disabled - no API key")
        
        st.markdown("""
        <small>
        🔒 Your API key is stored locally and never shared.<br>
        💡 Get your free API key from <a href="https://platform.openai.com/api-keys" target="_blank">OpenAI Platform</a>
        </small>
        """, unsafe_allow_html=True)

    st.divider()

    if st.button("🔄 Check API Status"):
        with st.spinner("Checking..."):
            if check_api_health():
                st.success("✅ API is running")
            else:
                st.error("❌ API is not reachable")
                st.info("Make sure the API server is running on port 8000")


col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📷 Scan Food Product")
    
    # Add toggle for input method
    input_method = st.radio(
        "Choose scanning method:",
        ["📁 Upload Image", "📸 Use Camera"],
        horizontal=True,
        help="Select how you want to provide the food product image"
    )
    
    uploaded_file = None
    
    if input_method == "📁 Upload Image":
        uploaded_file = st.file_uploader(
            "Choose a food product image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image of a packaged food product"
        )
    else:
        # Camera input section
        st.markdown("**📸 Camera Capture**")
        
        # Camera capture using Streamlit's camera input
        camera_image = st.camera_input(
            "Take a photo of the food product",
            help="Position the nutrition label clearly in the camera frame"
        )
        
        if camera_image is not None:
            # Convert camera image to file-like object
            from io import BytesIO
            import tempfile
            
            # Create a temporary file to simulate uploaded file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                tmp_file.write(camera_image.getvalue())
                tmp_file.seek(0)
                
                # Create a file-like object that mimics uploaded file
                class CameraFile:
                    def __init__(self, name, content, type):
                        self.name = name
                        self.content = content
                        self.type = type
                    
                    def getvalue(self):
                        return self.content
                
                uploaded_file = CameraFile(
                    "camera_capture.jpg",
                    camera_image.getvalue(),
                    "image/jpeg"
                )
                
                st.success("📸 Photo captured successfully!")
                
                # Show camera tips
                with st.expander("💡 Camera Tips for Best Results", expanded=False):
                    st.markdown("""
                    **For optimal OCR results:**
                    - 📱 Hold camera steady and parallel to the label
                    - 💡 Ensure good lighting, avoid shadows
                    - 📐 Keep the nutrition label flat and centered
                    - 🔍 Focus so text is sharp and readable
                    - 📏 Fill the frame with the nutrition facts panel
                    - ⚡ Avoid glare from glossy packaging
                    """)

    product_name = st.text_input(
        "Product Name (Optional)",
        placeholder="e.g., Chocolate Chip Cookies",
        help="Enter the product name for better analysis"
    )

    analyze_button = st.button(
        "🔍 Analyze Food",
        type="primary",
        use_container_width=True
    )

with col2:
    st.subheader("📊 Analysis Result")

    if uploaded_file is not None:
        st.session_state.uploaded_image = uploaded_file.getvalue()
        image = Image.open(io.BytesIO(st.session_state.uploaded_image))
        
        # Dynamic caption based on input method
        image_caption = "📁 Uploaded Image" if input_method == "📁 Upload Image" else "📸 Camera Capture"
        st.image(image, caption=image_caption, use_column_width=True)
        
        # Show image processing info
        if input_method == "📸 Use Camera":
            st.info("🔍 Processing camera image for OCR analysis...")

    if analyze_button and uploaded_file is not None:
        with st.spinner("Analyzing food product... This may take a moment."):
            response = call_analyze_api(uploaded_file, product_name)

            if response is None:
                st.error("Could not connect to the API. Please ensure the server is running.")
            elif response.status_code == 200:
                result = response.json()
                st.session_state.analysis_result = result
            else:
                st.error(f"Analysis failed: {response.text}")

if st.session_state.analysis_result:
    result = st.session_state.analysis_result

    st.divider()
    st.subheader("🎯 Health Score")

    score = result['health_score']
    classification = result['classification']

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric(
            label="Health Score",
            value=f"{score}/100",
            delta=None
        )

    with metric_col2:
        emoji = get_classification_emoji(classification)
        st.metric(
            label="Classification",
            value=f"{emoji} {classification}",
            delta=None
        )

    with metric_col3:
        score_color = get_score_color(score)
        st.markdown(
            f"""
            <div style="
                background-color: {'#d4edda' if score >= 70 else '#fff3cd' if score >= 40 else '#f8d7da'};
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                color: {'#155724' if score >= 70 else '#856404' if score >= 40 else '#721c24'};
            ">
                <h2>{score}</h2>
                <p>out of 100</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    st.subheader("📋 Nutritional Information")

    nutrients = result.get('nutrients', {})
    if nutrients:
        nutrient_cols = st.columns(3)
        nutrient_items = list(nutrients.items())

        for idx, (key, value) in enumerate(nutrient_items):
            with nutrient_cols[idx % 3]:
                st.metric(
                    label=key.replace('_', ' ').title(),
                    value=f"{value}"
                )
    else:
        st.info("No nutritional data could be extracted from the image.")

    st.divider()
    st.subheader("🔍 Professional Nutrition Analysis")

    # Display all extracted nutrients from OCR
    nutrients = result.get('nutrients', {})
    breakdown = result.get('score_breakdown', {})
    
    if nutrients or breakdown:
        # Create tabs for different views
        tab1, tab2, tab3 = st.tabs(["📊 Complete Nutrition Profile", "⚖️ Health Impact Analysis", "📈 Daily Value Reference"])
        
        with tab1:
            st.markdown("**All Extracted Nutrients from Image Analysis**")
            
            # Professional nutrition table
            nutrition_data = []
            for nutrient, value in nutrients.items():
                # Get corresponding breakdown info if available
                breakdown_info = breakdown.get(nutrient.lower().replace(' ', '_'), {})
                
                # Determine daily value percentage (standardized)
                daily_values = {
                    'calories': 2000, 'protein': 50, 'carbohydrates': 300, 'fat': 65,
                    'fiber': 25, 'sugar': 50, 'sodium': 2300, 'cholesterol': 300,
                    'saturated_fat': 20, 'trans_fat': 2, 'vitamin_c': 90, 'vitamin_d': 20,
                    'calcium': 1300, 'iron': 18, 'potassium': 4700
                }
                
                dv_percentage = 0
                if nutrient.lower() in daily_values and isinstance(value, (int, float)):
                    dv_percentage = round((value / daily_values[nutrient.lower()]) * 100, 1)
                
                # Status indicator
                status = breakdown_info.get('status', 'unknown')
                status_emoji = {
                    'good': '✅', 'moderate': '⚠️', 'concern': '❌', 'unknown': '❓'
                }.get(status, '❓')
                
                nutrition_data.append({
                    'Nutrient': nutrient.replace('_', ' ').title(),
                    'Amount': f"{value}g" if isinstance(value, (int, float)) else str(value),
                    'Daily Value %': f"{dv_percentage}%" if dv_percentage > 0 else "N/A",
                    'Health Impact': f"{status_emoji} {status.title()}",
                    'Contribution to Score': f"{breakdown_info.get('contribution', 0):+.1f}" if breakdown_info.get('contribution') else "N/A"
                })
            
            # Sort by impact (absolute contribution) - optimized
            def get_contribution_value(x):
                contrib = x['Contribution to Score']
                if contrib == 'N/A':
                    return 0
                try:
                    return abs(float(contrib.replace('+', '').replace('-', '')))
                except:
                    return 0
            
            nutrition_data.sort(key=get_contribution_value, reverse=True)
            
            # Cache the first dataframe to prevent lagging
            if 'nutrition_df_cache' not in st.session_state:
                st.session_state.nutrition_df_cache = nutrition_data
            
            st.dataframe(
                st.session_state.nutrition_df_cache,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Health Impact": st.column_config.TextColumn(
                        "Health Impact",
                        help="Green = Good, Yellow = Moderate, Red = Concern"
                    )
                }
            )
            
            # Professional summary - define variables before use
            total_nutrients = len(nutrients)
            concerns_count = sum(1 for info in breakdown.values() if info.get('status') == 'concern')
            good_count = sum(1 for info in breakdown.values() if info.get('status') == 'good')
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Nutrients", total_nutrients)
            with col2:
                st.metric("Concerns", concerns_count, delta=None)
            with col3:
                st.metric("Good Levels", good_count, delta=None)
            with col4:
                st.metric("Analysis Quality", "Professional" if total_nutrients > 5 else "Basic")
        
        with tab2:
            st.markdown("**Health Impact Breakdown**")
            
            if breakdown:
                # Enhanced breakdown table with professional metrics
                enhanced_breakdown = []
                for nutrient, details in breakdown.items():
                    value = details.get('value', 0)
                    threshold = details.get('threshold', 0)
                    contribution = details.get('contribution', 0)
                    status = details.get('status', 'unknown')
                    
                    # Calculate percentage of threshold
                    threshold_percentage = 0
                    if threshold > 0:
                        threshold_percentage = round((value / threshold) * 100, 1)
                    
                    # Visual indicators
                    status_color = {
                        'good': '🟢', 'moderate': '🟡', 'concern': '🔴', 'unknown': '⚪'
                    }.get(status, '⚪')
                    
                    # Risk level
                    risk_level = "Low" if status == 'good' else "Medium" if status == 'moderate' else "High" if status == 'concern' else "Unknown"
                    
                    enhanced_breakdown.append({
                        'Nutrient': nutrient.replace('_', ' ').title(),
                        'Measured Value': f"{value}g",
                        'Recommended Limit': f"{threshold}g",
                        '% of Limit': f"{threshold_percentage}%",
                        'Risk Level': f"{status_color} {risk_level}",
                        'Score Impact': f"{contribution:+.1f}",
                        'Status': status.title()
                    })
                
                # Sort by score impact - optimized
                def get_score_impact(x):
                    try:
                        return abs(float(x['Score Impact'].replace('+', '').replace('-', '')))
                    except:
                        return 0
                
                enhanced_breakdown.sort(key=get_score_impact, reverse=True)
                
                # Cache the enhanced breakdown to prevent re-rendering
                if 'enhanced_breakdown_cache' not in st.session_state:
                    st.session_state.enhanced_breakdown_cache = enhanced_breakdown
                
                st.dataframe(
                    st.session_state.enhanced_breakdown_cache,
                    use_container_width=True,
                    hide_index=True
                )
                
                # Professional recommendations based on breakdown
                st.markdown("**🎯 Professional Recommendations**")
                high_concern_nutrients = [n['Nutrient'] for n in enhanced_breakdown if n['Risk Level'].startswith('🔴')]
                moderate_concern_nutrients = [n['Nutrient'] for n in enhanced_breakdown if n['Risk Level'].startswith('🟡')]
                
                if high_concern_nutrients:
                    st.error(f"⚠️ **High Priority**: Reduce intake of: {', '.join(high_concern_nutrients)}")
                if moderate_concern_nutrients:
                    st.warning(f"📝 **Monitor**: Keep an eye on: {', '.join(moderate_concern_nutrients)}")
                if not high_concern_nutrients and not moderate_concern_nutrients:
                    st.success("✅ **Excellent**: This product meets all nutritional guidelines!")
            else:
                st.info("No detailed health impact analysis available.")
        
        with tab3:
            st.markdown("**Daily Value Reference Guide**")
            
            # Professional daily value reference table
            dv_reference = [
                {"Nutrient": "Calories", "Daily Value": "2000 kcal", "Based on": "2,000 calorie diet"},
                {"Nutrient": "Total Fat", "Daily Value": "65g", "Based on": "FDA guidelines"},
                {"Nutrient": "Saturated Fat", "Daily Value": "20g", "Based on": "< 10% of calories"},
                {"Nutrient": "Trans Fat", "Daily Value": "2g", "Based on": "FDA limit"},
                {"Nutrient": "Cholesterol", "Daily Value": "300mg", "Based on": "AHA guidelines"},
                {"Nutrient": "Sodium", "Daily Value": "2300mg", "Based on": "FDA limit"},
                {"Nutrient": "Total Carbohydrates", "Daily Value": "300g", "Based on": "FDA guidelines"},
                {"Nutrient": "Dietary Fiber", "Daily Value": "25g", "Based on": "25g per day"},
                {"Nutrient": "Total Sugars", "Daily Value": "50g", "Based on": "WHO recommendation"},
                {"Nutrient": "Protein", "Daily Value": "50g", "Based on": "0.8g per kg body weight"},
                {"Nutrient": "Vitamin D", "Daily Value": "20mcg", "Based on": "600 IU"},
                {"Nutrient": "Calcium", "Daily Value": "1300mg", "Based on": "Adult requirements"},
                {"Nutrient": "Iron", "Daily Value": "18mg", "Based on": "Adult requirements"},
                {"Nutrient": "Potassium", "Daily Value": "4700mg", "Based on": "AHA guidelines"}
            ]
            
            st.dataframe(
                dv_reference,
                use_container_width=True,
                hide_index=True
            )
            
            st.markdown("""
            **📚 Professional Standards Used:**
            - FDA (Food and Drug Administration) guidelines
            - WHO (World Health Organization) recommendations
            - AHA (American Heart Association) standards
            - USDA Dietary Reference Intakes
            
            **ℹ️ Note:** Daily values are based on a 2,000 calorie diet. Individual needs may vary based on age, gender, activity level, and health conditions.
            """)
    
    else:
        st.warning("📸 No nutrition data extracted from the image. Please ensure the nutrition label is clearly visible and try again.")
        st.info("""💡 **Tips for better OCR results:**
        - Use clear, well-lit images
        - Ensure nutrition label is flat and not distorted
        - Avoid glare and shadows on the label
        - Check that text is readable in the image""")

    st.divider()
    st.subheader("💡 AI Health Insight")

    if result.get('llm_insight'):
        # Check if it's AI-generated or fallback
        insight_text = result['llm_insight']
        is_ai_generated = st.session_state.openai_api_key and "**EatSafe AI Analysis" not in insight_text
        
        st.markdown(f"""
        <div style="
            background-color: {'#e7f3ff' if is_ai_generated else '#f0f8f0'};
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid {'#2196F3' if is_ai_generated else '#4CAF50'};
            color: #1a1a1a;
        ">
            <strong style="color: {'#1976D2' if is_ai_generated else '#2E7D32'};">{'🤖 AI-Powered Insight' if is_ai_generated else '🧠 Professional Analysis'}</strong><br><br>
            <div style="color: #333333; line-height: 1.6;">
            {insight_text}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if is_ai_generated:
            st.caption("*Generated by OpenAI GPT-3.5 Turbo*")
        else:
            st.caption("*Professional nutrition analysis by EatSafe AI*")
    else:
        if st.session_state.openai_api_key:
            st.error("AI insights unavailable. The API key may be invalid or there was an error connecting to OpenAI.")
        else:
            st.info("🔑 Enter your OpenAI API key in the sidebar to enable AI-powered health insights.")

    st.divider()
    st.subheader("⚠️ Concerns")

    concerns = result.get('concerns', [])
    if concerns:
        for concern in concerns:
            st.warning(concern)
    else:
        st.success("No major concerns identified!")

    st.divider()
    st.subheader("📝 Recommendations")

    recommendations = result.get('recommendations', {})

    if recommendations:
        if recommendations.get('nutrient_specific'):
            st.write("**Nutrient-Specific Recommendations:**")
            for rec in recommendations['nutrient_specific']:
                st.write(f"- {rec}")

        if recommendations.get('general'):
            st.write("**General Recommendations:**")
            for rec in recommendations['general']:
                st.write(f"- {rec}")
    else:
        st.info("No specific recommendations available.")

    st.divider()
    st.subheader("📄 Extracted Text")

    extracted_text = result.get('extracted_text', '')
    if extracted_text:
        with st.expander("View extracted text from image"):
            st.text(extracted_text)
    else:
        st.info("No text could be extracted from the image.")

    st.divider()

    if st.button("🗑️ Clear Results"):
        st.session_state.analysis_result = None
        st.session_state.uploaded_image = None
        st.rerun()

st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: gray;">
        <p>EatSafe AI - Food Health Analyzer | Powered by Computer Vision, NLP & ML</p>
    </div>
    """,
    unsafe_allow_html=True
)
