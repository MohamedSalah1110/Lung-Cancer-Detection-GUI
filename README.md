
# Lung Cancer Detection GUI Application

## 📌 Project Overview
This project is a desktop medical application that detects and classifies lung cancer types from medical images using image processing and machine learning techniques.
The system provides a simple graphical user interface (GUI) that allows users to upload a lung image and receive a predicted cancer type.

This project was developed as part of the **Medical Electronics course**.

---

## 🩺 Lung Cancer Classes
The system classifies lung images into three categories:
- bengin
- cancer
- normal

---

## 🧠 Methodology
The project pipeline consists of the following stages:

1. Image preprocessing (cropping and grayscale conversion)
2. Lung segmentation using the Watershed algorithm
3. Feature extraction using a Convolutional Neural Network (CNN)
4. Feature selection using Chi-Square (χ²) statistical method
5. Classification using a Random Forest classifier
6. Graphical User Interface (GUI) built using Tkinter

---

## 🛠 Technologies Used
- Python
- TensorFlow / Keras
- Scikit-learn
- Scikit-image
- NumPy
- SciPy
- Tkinter
- Pillow (PIL)

---

## 🖥 Graphical User Interface
The GUI allows the user to:
- Browse and select a lung image
- Display the selected image
- Predict the lung cancer type
- View predicted and actual labels

## 🎥 GUI Demo
![GUI Demo](assets/gui_demo.gif)

---

## 📂 Project Structure
```
Lung-Cancer-Detection-GUI/
│
├── data/
│   ├── train/
│   └── test/
│
├── assets/
│   ├── doctor.jpg
│   └── gui_demo.gif
│
├── src/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── feature_extractor.py
│   └── train_model.py
│
├── gui/
│   └── medical_app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Run the Application
From the project root directory:
```bash
python -m gui.medical_app
```

---

## 📌 Notes
- The dataset is excluded from GitHub using `.gitignore`.
- Model training occurs at application startup.
- This project is intended for educational and research purposes only.

---

## 🎓 Academic Context
- Course: Medical Electronics
- Level: Third Year – Faculty of Engineering Mansoura University - Electronics and Communication Department 
- Project Type: Image Processing and Machine Learning Application
