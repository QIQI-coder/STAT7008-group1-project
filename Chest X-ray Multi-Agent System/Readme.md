# MAS-CXR: Multi-Agent System for Chest X-ray Analysis

A modular Streamlit application integrating disease classification, radiology report generation, and visual question answering (VQA).

---

## 1. Software Positioning

MAS-CXR is a prototype intelligent chest X-ray analysis system built for the STAT7008 Topic 6 coursework.

The goal is to unify several specialized medical imaging models into a single interactive tool, demonstrating:

- Modular system architecture (Option A)
- Integration of multiple independent AI models
- A clean and intuitive web interface
- End-to-end CXR analysis workflow

This application is designed as a developer-oriented, research-prototype tool, enabling users to upload a chest X-ray and run multiple analyses through clearly defined modules.

---

## 2. Main Features

### 2.1 Image Upload & Management
- Supports PNG, JPG, JPEG, and DICOM (.dcm) files
- Uploaded image saved as `uploaded_images/test.jpg`
- Preview is displayed immediately in the main panel
- Session state ensures smooth navigation across modules

---

### 2.2 Interactive Disease Classification (torchxrayvision DenseNet121)
**Triggered by:** “Interactive Classification”

**Model:** DenseNet121 (res224-all) from torchxrayvision

**Pipeline:**
1. Load with `skimage`
2. Normalize using torchxrayvision preprocessing
3. Convert to single-channel imag
4. Center crop & resize to 224×224
5. Run prediction with DenseNet121
6. Return probability dictionary for 18 thoracic pathologies

**Frontend visualization:**
- Sorted probabilities (descending)

- Risk tiers:
  - 🔴 High Risk (> 0.6)
  - 🟡 Medium Risk (0.4–0.6)
  - 🟢 Low Risk (< 0.4)
- Progress bars + percentage values
- Summary of abnormal findings

**Purpose:** Provides a clear interactive overview of model-predicted abnormalities.

---

### 2.3 Automated Radiology Report Generation
**Triggered by:** “Automated Report Generation”

**Process:**
- Calls `chex_report.py` using `subprocess.run`
- Waits for output `chex_reports/result.txt`
- Cleans and formats report text
- Displays output in a scrollable card
- Supports `.txt` download

**Purpose:** Automatically produces a radiology findings draft from the input X-ray.

---

### 2.4 Visual Question Answering (VQA)
**Triggered by:** “VQA”

**Features:**
- Chat-style interaction
- Natural-language query input (e.g., “Is the heart enlarged?”)
- Uses `answer_vqa(image_path, query)` from `chex_vqa_core.py`
- Replies appended to chat history

**Purpose:** Allows interactive free-text querying about the image content.

---

### 2.5 Modern Streamlit UI
- Gradient background
- Glass-style content blocks
- Styled sidebar buttons with hover effects
- Scrollable report container
- Clear page transitions: `landing → preview → classify / report / vqa`

---

## 3. Project Structure

```text
MAS-CXR/
├── app.py                 # Main Streamlit application
├── chex_report.py         # External report generator
├── chex_vqa_core.py       # VQA module
├── chex_reports/
│   └── result.txt         # Auto-generated report
├── uploaded_images/       # Temporary storage for uploaded CXRs
└── README.md              # Documentation
```

---

## 4. Environment & Dependencies

Key packages (from pip freeze):

```text
| Package          | Version                |
|------------------|------------------------|
| python           |(Conda base environment)|
| streamlit        | 1.51.0                 |
| torch            | 2.6.0+cu124            |
| torchvision      | 0.21.0+cu124           |
| torchaudio       | 2.6.0+cu124            |
| torchxrayvision  | 1.4.0                  |
| scikit-image     | 0.25.2                 |
| scipy            | 1.16.3                 |
| numpy            | (from conda)           |
| transformers     | 4.40.0                 |
| tqdm             | 4.67.1                 |
```

These versions are compatible with the provided code.

---

## 5. Installation

### 5.1 Download the Project
This project is provided as a local submission package.  
Extract the folder `MAS-CXR` into your working directory.

### 5.2 Navigate to the project directory
```bash
cd MAS-CXR
```

### 5.3 Install dependencies
```bash
pip install -r requirements.txt
```
If PyTorch installation fails, install matching CUDA wheels manually.

---

## 6. Running the Application
```bash
streamlit run app.py
```
The interface will appear at:
```bash
http://10.21.5.176:8501/
```

---

## 7. Usage Instructions

### **Step 1 — Upload an X-ray image**
Open the sidebar and click `Upload a Chest X-ray Image`.  
Supported formats include `PNG, JPG, JPEG, and DICOM (.dcm)`.  
The uploaded image will automatically be saved to: `uploaded_images/test.jpg`.
A preview of the image will appear in the main display area.

---

### **Step 2 — Select a module**
Choose one of the three available analysis tools from the sidebar:

- **Interactive Classification**  
  Runs a DenseNet121 model to detect 18 common pathologies and displays probability bars and risk tiers.

- **Automated Report Generation**  
  Calls the external script `chex_report.py`, generates a textual radiology report, and displays it in a scrollable panel with a download option.

- **Visual Question Answering (VQA)**  
  Allows natural-language interaction (e.g., *“Is the heart enlarged?”*) and returns model-generated responses in a chat interface.

---

### **Step 3 — View results**
All results are displayed in the main workspace:

- Classification: probability bars + color-coded risk levels + summarized findings  
- Report Generation: clean formatted report, scrollable + downloadable  
- VQA: chat conversation with persistent message history  

The UI is dynamic and updates automatically depending on the selected mode.

---
## 8. Code Components Overview

### `generate_disease_probabilities(path)`
- Loads and preprocesses the chest X-ray image  
- Converts image to single-channel grayscale  
- Applies center crop and resizes to 224×224  
- Performs inference using **DenseNet121 (torchxrayvision)**  
- Returns a dictionary mapping: `{ pathology_name: probability }`

---

### `run_classification(image_file, saved_image_path)`
- Executes the external script `chex_report.py` through `subprocess.run`  
- Waits for the generated output file: `chex_reports/result.txt`
- Reads and cleans the resulting radiology report  
- Removes markdown symbols and formats readable sections  
- Returns a cleaned multi-line report string

---

### `clean_report(report_text)`
- Removes `**` markdown bold syntax  
- Inserts line breaks before each bracketed tag `[ ... ]`  
- Formats the report for improved readability  

---

### `answer_vqa(image_path, user_query)`
- Accepts the image path + natural-language question  
- Calls the VQA model defined in `chex_vqa_core.py`  
- Generates text-based answers  
- Used within a chat-style interface  

---

### Session State Variables
The application relies heavily on Streamlit session state to preserve user workflow:

```text
| Variable                 | Description                                                     |
|--------------------------|-----------------------------------------------------------------|
| `uploaded_file`          | Raw uploaded file object                                        |
| `saved_image_path`       | Local path of the saved image                                   |
| `classification_results` | Stored report-generation output                                 |
| `disease_probabilities`  | Cached DenseNet121 predictions                                  |
| `page_mode`              | Current page state: landing / preview / classify / report / vqa |
| `messages`               | Chat history for VQA                                            |
```

---
## 9. License
This project is developed for STAT7008 Coursework and not intended for clinical use.

