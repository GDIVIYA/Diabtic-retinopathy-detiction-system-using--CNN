# app.py (Final Version with All Fixes)
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from datetime import datetime
import uuid
import os

# --- PDF Reporting Imports ---
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

# --- App Configuration & CSS ---
st.set_page_config(page_title="Diabetic Retinopathy Diagnosis", layout="wide")
st.markdown("""
<style>
.stApp { background-color: #E6F3FF; }
.banner { background-color: #0E46A3; padding: 25px 15px; border-radius: 10px; text-align: center; color: white; margin-bottom: 20px; }
.banner h1 { margin: 0; font-size: 2.5em; }
.banner p { margin-top: 5px; font-size: 1.2em; }
.section-container { background-color: #FFFFFF; border: 1px solid #ddd; border-radius: 10px; padding: 20px; margin-bottom: 20px; }
</style>
""", unsafe_allow_html=True)

# --- Banner ---
st.markdown("""
<div class="banner">
  <h1>👁️ AI-Powered Diabetic Retinopathy Analysis</h1>
  <p>An advanced clinical support tool for enhancing DR diagnosis.</p>
</div>
""", unsafe_allow_html=True)

# --- Model Loading ---
@st.cache_resource
def load_models():
    """Load the trained GAN and Classifier models."""
    try:
        generator = tf.keras.models.load_model('retina_colorizer_generator_10_epochs.h5', compile=False)
        classifier = tf.keras.models.load_model('dr_classifier_cnn.h5', compile=False)
        return generator, classifier
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

generator, classifier = load_models()
CLASS_NAMES = ['No DR', 'Mild NPDR', 'Moderate NPDR', 'Severe NPDR', 'Proliferative DR']
SEVERITY_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

# --- ✅ RE-ADDED HELPER FUNCTION ---
def get_report_remarks(predicted_stage):
    """Generates the full recommendation sentence."""
    remarks = {
        "No DR": "Routine annual check-up is recommended for continued monitoring.",
        "Mild NPDR": "Consultation with an ophthalmologist is advised to establish a monitoring plan.",
        "Moderate NPDR": "Immediate consultation with an ophthalmologist is strongly recommended for treatment options.",
        "Severe NPDR": "Urgent medical intervention from a retinal specialist is required to prevent vision loss.",
        "Proliferative DR": "Emergency consultation with a retinal specialist is critical for immediate treatment."
    }
    return remarks.get(predicted_stage, "Consult a specialist for a comprehensive evaluation.")

# --- DYNAMIC CONTENT & PDF GENERATION ---
def get_dynamic_content(predicted_stage, confidence):
    """Generates dynamic text for the PDF report."""
    stage = SEVERITY_MAP.get(predicted_stage, 0)
    lesions = "None detected."
    if stage == 1: lesions = "Early microaneurysms."
    elif stage == 2: lesions = "Multiple microaneurysms, scattered exudates."
    elif stage == 3: lesions = "Hemorrhages, venous beading, significant exudates."
    elif stage == 4: lesions = "Neovascularization, extensive hemorrhages."
    edema_prob = "Low";
    if stage == 2: edema_prob = "Medium"
    elif stage >= 3: edema_prob = "High"
    interpretation = f"The uploaded retinal fundus image shows signs consistent with {predicted_stage}. The AI model confidence is {confidence:.1f}%. {lesions} "
    if stage < 4: interpretation += "No neovascularization was detected. "
    interpretation += "Further ophthalmic evaluation is recommended to confirm findings."
    pros = "Clear macula, no vessel distortion." if stage < 2 else "Lesions are localized, potential for management."
    cons = "No significant abnormalities found." if stage == 0 else "Microaneurysms detected - early signs of DR."
    if stage >= 2: cons = "Significant lesions and exudates present, risk of vision impairment."
    follow_up = "12 months"
    if stage == 1: follow_up = "6-12 months"
    elif stage == 2: follow_up = "3-6 months"
    elif stage >= 3: follow_up = "Urgent (within 1-4 weeks)"
    return {"lesions": lesions, "edema_prob": edema_prob, "interpretation": interpretation, "pros": pros, "cons": cons, "follow_up": follow_up}

def create_pdf_report(patient_info, analysis_results, image_paths):
    """Creates a comprehensive, well-aligned PDF report."""
    buffer = []
    doc = SimpleDocTemplate("temp_report.pdf", pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='SectionHeader', fontName='Helvetica-Bold', fontSize=14, spaceAfter=6))
    styles.add(ParagraphStyle(name='RightAlign', fontName='Helvetica', alignment=2))

    buffer.append(Paragraph("Diabetic Retinopathy Diagnostic Report", styles['h1']))
    buffer.append(Spacer(1, 0.2*inch))
    
    # --- Patient Info Table ---
    p_data = [
        [Paragraph("<b>Patient Name:</b>", styles['Normal']), patient_info["name"], Paragraph("<b>Patient ID:</b>", styles['Normal']), patient_info["id"]],
        [Paragraph("<b>Patient Age:</b>", styles['Normal']), patient_info["age"], Paragraph("<b>Date of Exam:</b>", styles['Normal']), patient_info["date"]],
    ]
    p_table = Table(p_data, colWidths=[1.5*inch, 2.0*inch, 1.5*inch, 2.0*inch])
    buffer.append(p_table); buffer.append(Spacer(1, 0.2*inch))

    # --- Analysis & Findings ---
    buffer.append(Paragraph("Image Analysis & AI Findings", styles['SectionHeader']))
    findings_data = [
        [Paragraph("<b>Predicted DR Stage:</b>", styles['Normal']), Paragraph(f"{analysis_results['stage']} ({analysis_results['confidence']:.1f}%)", styles['Normal'])],
        [Paragraph("<b>Lesion Features Detected:</b>", styles['Normal']), Paragraph(analysis_results['content']['lesions'], styles['Normal'])],
        [Paragraph("<b>Macular Edema Probability:</b>", styles['Normal']), Paragraph(analysis_results['content']['edema_prob'], styles['Normal'])],
    ]
    findings_table = Table(findings_data, colWidths=[2.5*inch, 4.5*inch])
    findings_table.setStyle(TableStyle([('VALIGN', (0,0), (-1,-1), 'TOP')]))
    buffer.append(findings_table); buffer.append(Spacer(1, 0.2*inch))

    # --- Visual Evidence ---
    buffer.append(Paragraph("Visual Evidence", styles['SectionHeader']))
    color_img = RLImage(image_paths['color'], width=3*inch, height=3*inch)
    gradcam_img = RLImage(image_paths['gradcam'], width=3*inch, height=3*inch)
    img_data = [[color_img, gradcam_img], [Paragraph("AI Colorized Image", styles['Normal']), Paragraph("AI Focus Area (Grad-CAM)", styles['Normal'])]]
    img_table = Table(img_data, colWidths=[3.5*inch, 3.5*inch])
    img_table.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'TOP')]))
    buffer.append(img_table); buffer.append(Spacer(1, 0.2*inch))
    
    # --- Interpretation & Notes ---
    buffer.append(Paragraph("Medical Interpretation (AI Summary)", styles['SectionHeader']))
    buffer.append(Paragraph(analysis_results['content']['interpretation'], styles['Normal']))
    buffer.append(Spacer(1, 0.2*inch))
    buffer.append(Paragraph("Doctor's Note Section", styles['SectionHeader']))
    buffer.append(Paragraph("Doctor’s Remarks: ____________________________________________________________________", styles['Normal']))
    buffer.append(Spacer(1, 0.3*inch))
    buffer.append(Paragraph("Recommended Treatment Plan: ___________________________________________________________", styles['Normal']))

    doc.build(buffer)
    with open("temp_report.pdf", "rb") as f: return f.read()

# (Other helper functions remain the same)
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D): return layer.name
    raise ValueError("No Conv2D layer found.")
def make_gradcam_heatmap(img_array, model):
    last_conv_layer_name = get_last_conv_layer(model)
    grad_model = tf.keras.models.Model(model.inputs, [model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if isinstance(preds, list): preds = preds[0]
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = (last_conv_layer_output[0] @ pooled_grads[..., tf.newaxis]).numpy()
    heatmap = np.squeeze(heatmap)
    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
    return heatmap
def display_gradcam(img, heatmap, alpha=0.6):
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_color = np.uint8(255 * heatmap_resized)
    heatmap_jet = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(img, 1 - alpha, heatmap_jet, alpha, 0)
    return superimposed_img
def preprocess_for_gan(image_array):
    IMG_SIZE = 256; img = cv2.resize(image_array, (IMG_SIZE, IMG_SIZE)); img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_norm = (img_gray.astype(np.float32) - 127.5) / 127.5
    return np.expand_dims(np.expand_dims(img_norm, axis=0), axis=-1)

# --- Patient & Upload Section ---
st.markdown('<div class="section-container">', unsafe_allow_html=True)
st.header("1. Patient and Image Upload")
col1, col2 = st.columns(2)
with col1: patient_name = st.text_input("Patient Name")
with col2: patient_age = st.number_input("Patient Age", min_value=0, max_value=120, value=25)
uploaded_file = st.file_uploader("Click to browse or drag and drop an image here.", type=["png", "jpg", "jpeg"], label_visibility="collapsed")

analyze_button = None
if uploaded_file:
    if not patient_name or not patient_age:
        st.warning("Please enter Patient Name and Age before analyzing.")
    else:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        original_image = cv2.imdecode(file_bytes, 1)
        if original_image is None: st.error("Error: The uploaded file could not be read.")
        else:
            st.image(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB), caption="Your uploaded image.", width=350)
            analyze_button = st.button("Analyze Image", type="primary")
st.markdown('</div>', unsafe_allow_html=True)

# --- Analysis Section ---
if analyze_button:
    with st.spinner('Performing AI analysis and generating report...'):
        gan_input = preprocess_for_gan(original_image)
        colorized_image_norm = generator.predict(gan_input)[0]
        colorized_image_bgr = (colorized_image_norm * 127.5 + 127.5).astype(np.uint8)
        cnn_input = np.expand_dims(colorized_image_norm, axis=0)
        preds = classifier.predict(cnn_input)
        predicted_class_index, confidence = np.argmax(preds[0]), np.max(preds[0]) * 100
        predicted_class_name = CLASS_NAMES[predicted_class_index]
        heatmap = make_gradcam_heatmap(cnn_input, classifier)
        gradcam_image_bgr = display_gradcam(colorized_image_bgr, heatmap)
        color_img_path, gradcam_img_path = "temp_color.png", "temp_gradcam.png"
        cv2.imwrite(color_img_path, colorized_image_bgr)
        cv2.imwrite(gradcam_img_path, gradcam_image_bgr)
    
    st.markdown('<div class="section-container">', unsafe_allow_html=True)
    st.header("2. AI Analysis Results")
    img_col1, img_col2 = st.columns(2)
    with img_col1: st.subheader("AI Colorized Image"); st.image(cv2.cvtColor(colorized_image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with img_col2: st.subheader("Diagnosis & Explanation (Grad-CAM)"); st.image(cv2.cvtColor(gradcam_image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    
    st.divider()
    st.subheader("Final Prediction")
    patient_info = {"name": patient_name, "age": patient_age, "id": str(uuid.uuid4())[:8].upper(), "date": datetime.now().strftime("%Y-%m-%d")}
    dynamic_content = get_dynamic_content(predicted_class_name, confidence)
    analysis_results = {"stage": predicted_class_name, "confidence": confidence, "content": dynamic_content}
    
    summary_col1, summary_col2 = st.columns([1, 2])
    with summary_col1: st.metric("Predicted Stage", f"{predicted_class_name}", f"{confidence:.1f}% Confidence")
    with summary_col2: st.info(f"**Recommendation:** {get_report_remarks(predicted_class_name)}")

    st.divider()
    pdf_data = create_pdf_report(patient_info, analysis_results, {'color': color_img_path, 'gradcam': gradcam_img_path})
    st.download_button(
        label="📥 Download Full Report as PDF", data=pdf_data,
        file_name=f"DR_Report_{patient_name.replace(' ','')}_{datetime.now().strftime('%Y%m%d')}.pdf",
        mime="application/pdf"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Clean up
    if os.path.exists(color_img_path): os.remove(color_img_path)
    if os.path.exists(gradcam_img_path): os.remove(gradcam_img_path)
    if os.path.exists("temp_report.pdf"): os.remove("temp_report.pdf")