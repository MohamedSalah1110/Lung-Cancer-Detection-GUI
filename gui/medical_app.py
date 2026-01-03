import os
import numpy as np
from tkinter import Tk, Button, Label, filedialog, messagebox
from PIL import Image, ImageTk

from src.preprocessing import preprocess_image
from src.segmentation import generate_markers
from src.train_model import train



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
TEST_DIR = os.path.join(BASE_DIR, "data", "test")

feature_extractor, selector, rf_model, class_names = train()
image_path = ""


def browse_image():
    global image_path
    image_path = filedialog.askopenfilename(initialdir=TEST_DIR)

    if image_path:
        img = Image.open(image_path).resize((250, 250))
        photo = ImageTk.PhotoImage(img)
        image_label.config(image=photo)
        image_label.image = photo


def predict_image():
    if not image_path:
        messagebox.showwarning("Warning", "Please select an image first")
        return

    img = preprocess_image(image_path)
    segmented = generate_markers(img)

    segmented = np.expand_dims(segmented, axis=(0, -1))
    features = feature_extractor.predict(segmented)
    selected = selector.transform(features)

    prediction = rf_model.predict(selected)[0]
    predicted_label = class_names[prediction]
    actual_label = os.path.basename(os.path.dirname(image_path))

    messagebox.showinfo(
        "Prediction",
        f"Predicted: {predicted_label}\nActual: {actual_label}"
    )


# GUI
root = Tk()
root.title("Lung Cancer Detection")
root.geometry("600x500")
root.resizable(False, False)

doctor_img = Image.open(os.path.join(ASSETS_DIR, "doctor.jpg"))
doctor_photo = ImageTk.PhotoImage(doctor_img)
Label(root, image=doctor_photo).pack()

image_label = Label(root)
image_label.place(x=240, y=250)

Button(root, text="Browse Image", command=browse_image).place(x=250, y=150)
Button(root, text="Predict", command=predict_image).place(x=250, y=200)

root.mainloop()
