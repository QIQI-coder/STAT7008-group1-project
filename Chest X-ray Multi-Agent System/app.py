import streamlit as st
import pandas as pd
import numpy as np
import time
import os
import subprocess
from datetime import datetime
from chex_vqa_core import answer_vqa
import torchxrayvision as xrv
import skimage, torch, torchvision
import numpy as np
import re
# -----------------------------------------------------------------------------
# 1. Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MAS-CXR: Multi-Agent Analysis",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for layout and styling
st.markdown("""
    <style>
    /* 1. Global Background */
    .stApp {
        background: rgb(240,242,246);
        background: linear-gradient(150deg, #e6f3ff 0%, #f0f2f6 60%, #ffffff 100%);
        background-attachment: fixed;
    }

    /* 2. Sidebar Background */
    [data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.6);
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.5);
    }

    /* 3. Sidebar Button Styling */
    [data-testid="stSidebar"] .stButton button {
        min-height: 60px !important;
        background: linear-gradient(to bottom, #ffffff, #f8f9fa) !important;
        border: 1px solid rgba(0, 0, 0, 0.08) !important;
        border-radius: 10px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03) !important;
        color: #2c3e50 !important;
        font-weight: 600 !important;
        white-space: pre-wrap !important;
        line-height: 1.2 !important;
        padding: 5px 10px !important;
    }

    [data-testid="stSidebar"] .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,123,255,0.15) !important;
        border-color: #0d6efd !important;
        color: #0d6efd !important;
        background: #fff !important;
    }
    
    /* 4. Report Card Styling */
    .report-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #0d6efd;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        font-family: 'Courier New', monospace;
        white-space: pre-wrap; /* Preserve line breaks */
        max-height: 300px;      /* 可调整为 400px / 500px */
        overflow-y: auto;  
    }
    
    /* 5. Content Blocks (Transparent background) */
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"] {
        background-color: rgba(255, 255, 255, 0.5);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.5);
    }
    
    /* 6. DataFrame Styling */
    div[data-testid="metric-container"], .stDataFrame {
        background-color: #ffffff;
        padding: 10px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    /* 7. 自定义等待消息样式 */
    .waiting-message {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        text-align: center;
    }
    
    /* 8. 分类结果样式 */
    .disease-result {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        margin: 8px 0;
        border-left: 4px solid #0d6efd;
    }
    .high-risk {
        border-left-color: #dc3545 !important;
        background-color: #fff5f5;
    }
    .medium-risk {
        border-left-color: #ffc107 !important;
        background-color: #fffbf0;
    }
    .low-risk {
        border-left-color: #28a745 !important;
        background-color: #f0fff4;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 新增：疾病分类函数
# -----------------------------------------------------------------------------
def generate_disease_probabilities(image_path):
    """
    使用torchxrayvision生成肺部疾病概率
    
    参数:
    - image_path: 图像文件路径
    
    返回:
    - 包含疾病名称和概率的字典
    """
    try:
        # 1) 读图 & 归一化到 xrv 习惯的范围
        img = skimage.io.imread(image_path)             # 可能是 (H,W) 或 (H,W,3/4)
        img = xrv.datasets.normalize(img, 255)          # -> float, 大致 [-1024, 1024]

        # 2) 统一成单通道 [H, W]
        if img.ndim == 3:                               # RGB 或 RGBA
            img = img[..., :3].mean(2)                  # 如果有 alpha，先丢掉；取 RGB 均值 -> (H,W)
        elif img.ndim == 2:                             # 灰度
            pass                                        # 已经是 (H,W)
        else:
            raise ValueError(f"Unexpected image ndim: {img.ndim}")

        # 3) 加上 channel 维度，变成 [1, H, W]
        img = img[None, ...].astype(np.float32)

        # 4) xrv 推荐的居中裁剪 + 缩放到 224
        transform = torchvision.transforms.Compose([
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(224),
        ])
        img = transform(img)                            # 仍是 numpy，形状 [1,224,224]

        # 5) 转成 torch tensor
        img = torch.from_numpy(img)

        # 6) 加载预训练模型并前向
        model = xrv.models.DenseNet(weights="densenet121-res224-all")
        with torch.no_grad():
            outputs = model(img[None, ...])             # [1, C] 概率（logits 过 Sigmoid）
        pred = dict(zip(model.pathologies, outputs[0].detach().cpu().numpy()))
        
        return pred
        
    except Exception as e:
        st.error(f"❌ 疾病分类过程中出错: {str(e)}")
        return None

# -----------------------------------------------------------------------------
# 新增：分类函数（执行外部命令并等待结果文件）
# -----------------------------------------------------------------------------
def run_classification(image_file, saved_image_path=None):
    """
    执行图像分类（生成 radiology report），使用外部脚本 chex_report.py
    全部后台执行，不展示任何调试信息，只展示最终报告。
    """

    try:
        result_file = "chex_reports/result.txt"

        # 删除旧结果
        if os.path.exists(result_file):
            os.remove(result_file)

        # --------------------------
        # 后台执行 chex_report.py（不显示任何调试输出）
        # --------------------------
        try:
            subprocess.run(
                ["python", "chex_report.py"],
                capture_output=True,
                text=True,
                timeout=120
            )
        except subprocess.TimeoutExpired:
            return "Error: processing timeout."
        except Exception as e:
            return f"Error running script: {str(e)}"

        # --------------------------
        # 等待结果文件 quietly（安静等待）
        # --------------------------
        max_wait = 60
        elapsed = 0
        interval = 1

        while elapsed < max_wait:
            if os.path.exists(result_file):
                break
            time.sleep(interval)
            elapsed += interval

        if not os.path.exists(result_file):
            return "Error: result file not generated."

        # --------------------------
        # 读取结果文件并返回
        # --------------------------
        with open(result_file, "r", encoding="utf-8") as f:
            report_text = f.read()

        return report_text
    
    except Exception as e:
        return f"Unexpected error: {str(e)}"

def clean_report(report_text):
    """
    清理报告文本：
    1. 删除 markdown 加粗符号 **
    2. 每遇到一个 [...] 就换行
    3. 保持句子间空行，提高可读性
    """
    if not report_text:
        return ""

    # 1. 去掉 **
    report_text = report_text.replace("**", "")

    # 2. 用正则在每个 [Something] 前加换行
    report_text = re.sub(r'\s*\[', r'\n[', report_text)

    # 3. 保证换行整齐（去掉多余空格）
    report_text = report_text.strip()

    return report_text


# -----------------------------------------------------------------------------
# 2. Session State Management
# -----------------------------------------------------------------------------
# Initialize session variables if they don't exist
if 'page_mode' not in st.session_state:
    st.session_state['page_mode'] = 'landing'
if 'uploaded_file' not in st.session_state:
    st.session_state['uploaded_file'] = None
if 'saved_image_path' not in st.session_state:
    st.session_state['saved_image_path'] = None
if 'classification_results' not in st.session_state:
    st.session_state['classification_results'] = None
# 新增：疾病概率结果存储
if 'disease_probabilities' not in st.session_state:
    st.session_state['disease_probabilities'] = None

# -----------------------------------------------------------------------------
# 3. Sidebar: Control Panel
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/ios/100/000000/lungs.png", width=60)
    st.markdown("## MAS-CXR Assistant")
    st.caption("Multi-Agent System for Chest X-ray Analysis")
    st.markdown("---")

    # --- A. Data Input ---
    st.subheader("📂 Image Input")

    # 🔧 Hide uploader when file already exists
    if st.session_state['uploaded_file'] is None:
        uploaded_file = st.file_uploader(
            "Upload a Chest X-Ray Image", 
            type=['png', 'jpg', 'jpeg', 'dcm'],
            help="Supported formats: PNG, JPG, DICOM. Please use MIMIC-CXR test set."
        )

        # Store file in session_state
        if uploaded_file is not None:
            st.session_state['uploaded_file'] = uploaded_file
            st.session_state['page_mode'] = 'preview'
            
            # 新增：保存图片到本地
            try:
                # 创建保存目录（如果不存在）
                save_dir = "uploaded_images"
                os.makedirs(save_dir, exist_ok=True)
                
                # 生成唯一文件名（时间戳+原始文件名）
                save_filename = f"test.jpg"
                save_path = os.path.join(save_dir, save_filename)
                
                # 保存文件
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getvalue())  # 使用 getvalue() 而不是 getbuffer()
                
                # 在session_state中保存路径
                st.session_state['saved_image_path'] = save_path
                st.toast("Image successfully uploaded", icon="✅")

                
                
            except Exception as e:
                st.error(f"❌ error when save image: {str(e)}")
    else:
        # 显示上传文件名（保持你原始文件名）
        st.success(f"📄 Uploaded: {st.session_state['uploaded_file'].name}")

        # Delete button
        if st.button("🗑️ Remove File"):
            # 同时删除本地保存的文件
            if st.session_state['saved_image_path'] and os.path.exists(st.session_state['saved_image_path']):
                try:
                    os.remove(st.session_state['saved_image_path'])
                    st.toast("🗑️ Local file also deleted", icon="🗑️")
                except Exception as e:
                    st.error(f"Error deleting local file: {e}")
            
            st.session_state['uploaded_file'] = None
            st.session_state['page_mode'] = 'landing'
            st.session_state['saved_image_path'] = None
            st.session_state['classification_results'] = None  # 清除分类结果
            st.session_state['disease_probabilities'] = None  # 清除疾病概率结果
            st.rerun()

    # --- B. Agent Selection ---
    st.subheader("⚙️ Analysis Tools")
    
    # Disable buttons if no image is uploaded
    btn_disabled = st.session_state['uploaded_file'] is None
    
    if btn_disabled:
        st.caption("Please upload an image to enable tools.")

    # Navigation Buttons
    if st.button("📊 Interactive Classification", disabled=btn_disabled, use_container_width=True):
        st.session_state['page_mode'] = 'classify'
        # 清除之前的分类结果，确保每次点击都会重新执行分类
        st.session_state['classification_results'] = None
        st.session_state['disease_probabilities'] = None  # 清除疾病概率结果

    if st.button("📝 Automated Report Generation", disabled=btn_disabled, use_container_width=True):
        st.session_state['page_mode'] = 'report'

    if st.button("💬 Visual Question Answering (VQA)", disabled=btn_disabled, use_container_width=True):
        st.session_state['page_mode'] = 'vqa'

    st.markdown("---")
    st.caption("HKU STAT7008 | Topic 6 Group 1 Project")

# -----------------------------------------------------------------------------
# 4. Main Display Area
# -----------------------------------------------------------------------------

st.title("Intelligent Chest X-Ray Analysis System")

# --- SCENARIO 1: No Image Uploaded ---
if st.session_state['uploaded_file'] is None:
    st.info("👋 **Welcome!** I am your AI assistant for X-ray interpretation.")
    st.markdown("""
    To get started, please **upload a Chest X-Ray image** from the sidebar.
    
    ### System Modules:
    *   **Interactive Classification**: Detects 14 common pathologies (CheXpert).
    *   **Automated Report Generation**: Produces a draft radiological report.
    *   **Visual Question Answering**: Answers your specific questions about the image.
    """)

# --- SCENARIO 2: Image Uploaded ---
else:
    # Create two columns: Image (Left) vs Results (Right)
    col_img, col_res = st.columns([0.4, 0.6], gap="large")

    with col_img:
        st.subheader("🩻 Uploaded X-Ray")
        st.image(st.session_state['uploaded_file'], use_container_width=True)
        
    with col_res:
        mode = st.session_state['page_mode']
        # --- MODE: PREVIEW (after upload image) ---
        if mode == 'preview':
            st.info("✅ Image loaded. Please select an analysis tool from the sidebar.")
        
        # --- MODE: LANDING (Default state) ---
        elif mode == 'landing':
            st.success("✅ Image loaded. Please select an analysis tool from the sidebar.")

        # --- MODE: CLASSIFICATION ---
        elif mode == 'classify':
            st.subheader("📊 Interactive Classification")
            st.markdown("Detecting the presence of 18 common chest X-ray pathologies using DenseNet model.")
            
            # 检查是否已经有疾病概率结果，如果没有则执行疾病概率生成
            if st.session_state['disease_probabilities'] is None:
                with st.spinner("Processing image, please wait..."):
                    disease_results = generate_disease_probabilities(st.session_state['saved_image_path'])
                st.session_state['disease_probabilities'] = disease_results
            else:
                disease_results = st.session_state['disease_probabilities']

            
            # 显示疾病概率结果
            if disease_results is not None:

                # ===================== SUMMARY FIRST =====================
                st.markdown("## 🔍 Summary")

                sorted_diseases = sorted(disease_results.items(), key=lambda x: x[1], reverse=True)
                high_risk_diseases = [(d, p) for d, p in sorted_diseases if p > 0.6]
                medium_risk_diseases = [(d, p) for d, p in sorted_diseases if 0.4 < p <= 0.6]

                if high_risk_diseases:
                    high_text = ", ".join([f"{d} ({p*100:.1f}%)" for d, p in high_risk_diseases])
                    st.warning(f"**High-Risk Findings ({len(high_risk_diseases)}):** {high_text}")

                if medium_risk_diseases:
                    mid_text = ", ".join([f"{d} ({p*100:.1f}%)" for d, p in medium_risk_diseases])
                    st.info(f"**Medium-Risk Findings ({len(medium_risk_diseases)}):** {mid_text}")

                if not high_risk_diseases and not medium_risk_diseases:
                    st.success("No significant abnormalities detected.")

                st.markdown("---")

                # ===================== DISEASE LIST BELOW SUMMARY =====================
                st.markdown("### 📋 Pathology Detection Results")

                col1, col2 = st.columns(2)

                with col1:
                    for disease, probability in sorted_diseases[:9]:
                        percentage = probability * 100

                        if probability > 0.6:
                            risk_level = "high-risk"
                            risk_text = "🔴 High Risk"
                        elif probability > 0.4:
                            risk_level = "medium-risk"
                            risk_text = "🟡 Medium Risk"
                        else:
                            risk_level = "low-risk"
                            risk_text = "🟢 Low Risk"

                        st.markdown(
                            f"""
                            <div class="disease-result {risk_level}">
                                <div style="display: flex; justify-content: space-between; align-items: center;">
                                    <strong>{disease}</strong>
                                    <span>{risk_text}</span>
                                </div>
                                <div style="margin-top: 8px;">
                                    <div style="background: #e9ecef; border-radius: 4px; height: 8px;">
                                        <div style="background: {'#dc3545' if probability > 0.6 else '#ffc107' if probability > 0.4 else '#28a745'}; 
                                                    width: {percentage}%; height: 8px; border-radius: 4px;"></div>
                                    </div>
                                    <div style="text-align: right; margin-top: 4px; font-weight: bold;">
                                        {percentage:.2f}%
                                    </div>
                                </div>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )

                with col2:
                    for disease, probability in sorted_diseases[9:]:
                        percentage = probability * 100

                        if probability > 0.6:
                            risk_level = "high-risk"
                            risk_text = "🔴 High Risk"
                        elif probability > 0.4:
                            risk_level = "medium-risk"
                            risk_text = "🟡 Medium Risk"
                        else:
                            risk_level = "low-risk"
                            risk_text = "🟢 Low Risk"

                        st.markdown(
                            f"""
                            <div class="disease-result {risk_level}">
                                <div style="display: flex; justify-content: space-between; align-items: center;">
                                    <strong>{disease}</strong>
                                    <span>{risk_text}</span>
                                </div>
                                <div style="margin-top: 8px;">
                                    <div style="background: #e9ecef; border-radius: 4px; height: 8px;">
                                        <div style="background: {'#dc3545' if probability > 0.6 else '#ffc107' if probability > 0.4 else '#28a745'}; 
                                                    width: {percentage}%; height: 8px; border-radius: 4px;"></div>
                                    </div>
                                    <div style="text-align: right; margin-top: 4px; font-weight: bold;">
                                        {percentage:.2f}%
                                    </div>
                                </div>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )

                
                    
            else:
                st.error("❌ Disease analysis failed, please try again or check image format.")

        # --- MODE: REPORT GENERATION ---
        elif mode == 'report':
            st.subheader("📝 Automated Report Generation")
            st.markdown("Generating a comprehensive radiological report based on image analysis.")

            # -----------------------------
            # 1. 如果还没生成，就执行生成
            # -----------------------------
            if st.session_state['classification_results'] is None:
                report_text = run_classification(
                    st.session_state['uploaded_file'],
                    st.session_state['saved_image_path']
                )
                st.session_state['classification_results'] = report_text

            # -----------------------------
            # 2. 清洗报告文本（不论是否刚生成）
            # -----------------------------
            report_result = clean_report(st.session_state['classification_results'])

            # -----------------------------
            # 3. 显示最终报告（第一次也会显示！）
            # -----------------------------
            st.markdown("""
                <h2 style="margin-bottom: 10px;">📄 Generated Radiology Report</h2>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="
                background: white;
                padding: 25px;
                border-radius: 12px;
                box-shadow: 0px 2px 8px rgba(0,0,0,0.1);
                font-size: 20px;
                line-height: 1.6;
                white-space: pre-wrap;
            ">
            {report_result}
            </div>
            """, unsafe_allow_html=True)


            # -----------------------------
            # 下载按钮
            # -----------------------------
            st.download_button(
                label="📥 Download Report (.txt)",
                data=report_result,
                file_name="radiology_report.txt",
                mime="text/plain",
                type="primary"
            )
                
            
        # --- MODE: VQA (Visual Question Answering) ---
        elif mode == 'vqa':
            st.subheader("💬 Visual Question Answering (VQA)")
            st.markdown("Ask specific questions about this X-ray in natural language.")
            
            # Container for chat history
            chat_container = st.container(height=400)
            
            if "messages" not in st.session_state:
                st.session_state.messages = [{"role": "assistant", "content": "I am ready. Ask me something like: 'Is the heart enlarged?'"}]

            # Display existing messages
            for msg in st.session_state.messages:
                chat_container.chat_message(msg["role"]).write(msg["content"])

            # Handle user input
            if prompt := st.chat_input("Type your question here..."):
                # 1. Display User Message
                st.session_state.messages.append({"role": "user", "content": prompt})
                chat_container.chat_message("user").write(prompt)
                
                # 2. 显示等待消息并调用VQA模型
                with chat_container:
                    with st.spinner("🤖 I'm thinking..."):
                        # 调用真实的VQA函数
                        try:
                            # 获取图片路径
                            image_path = st.session_state['saved_image_path']
                            
                            # 检查图片路径是否存在
                            if not os.path.exists(image_path):
                                st.error(f"❌ Image doesn't exist: {image_path}")
                                response_text = "Sorry, I can't find the image. Please upload the iamge again."
                            else:
                                # 调用answer_vqa函数
                                response_text = answer_vqa(image_path, prompt)
                                
                        except Exception as e:
                            st.error(f"❌ An error occurred during VQA processing.: {str(e)}")
                            response_text = f"Sorry, an error occurred while processing your issue.: {str(e)}"
                
                # 3. 显示模型回答
                st.session_state.messages.append({"role": "assistant", "content": response_text})
                chat_container.chat_message("assistant").write(response_text)