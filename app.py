import tensorflow as tf
import cv2
import numpy as np
from tkinter import Tk, Label, Button, filedialog, Canvas, Frame  # Added Frame to the import
from PIL import Image, ImageTk
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load the trained model
model = tf.keras.models.load_model('mask_detection.h5')  # Ensure the path is correct

# Load the face detection model from OpenCV
face_net = cv2.dnn.readNetFromCaffe('deploy.prototxt', 'res10_300x300_ssd_iter_140000.caffemodel')

# Class names
label_pair_reversed = {
    0: 'with_mask',
    1: 'without_mask',
    2: 'mask_weared_incorrect'
}

# Prediction function
def predict_image(filepath, canvas, label_widget):
    image = cv2.imread(filepath)
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    labels_found = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.2:
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (startX, startY, endX, endY) = box.astype("int")

            face = image[startY:endY, startX:endX]
            if face.size == 0:
                continue
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = tf.expand_dims(face, axis=0)
            face = preprocess_input(face)

            pred = model.predict(face, verbose=0)
            label_idx = np.argmax(pred)
            label_name = label_pair_reversed[label_idx]
            confidence_pct = np.max(pred) * 100

            text = f"{label_name} ({confidence_pct:.1f}%)"
            labels_found.append(text)

            cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(image, text, (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Convert from BGR to RGB then to ImageTk
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(image_rgb)

    # Resize image for display
    base_width = 600
    w_percent = base_width / img_pil.width
    h_size = int(img_pil.height * w_percent)
    img_resized = img_pil.resize((base_width, h_size), Image.Resampling.LANCZOS)

    img_tk = ImageTk.PhotoImage(img_resized)
    canvas.config(width=base_width, height=h_size)
    canvas.create_image(0, 0, anchor="nw", image=img_tk)
    canvas.image = img_tk

    # Display the result in the label
    if labels_found:
        label_widget.config(text="\n".join(labels_found), fg="green")
    else:
        label_widget.config(text="No face detected", fg="red")

# Function to select an image
def select_image():
    filepath = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if filepath:
        predict_image(filepath, canvas, result_label)

# Set up Tkinter window
root = Tk()
root.title("Face Mask Detection")
root.configure(bg="gray")  # Match the gray background from the image

# Create a header frame for the title
header_frame = Frame(root, bg="#003087", height=50)  # Now Frame is recognized
header_frame.pack(side="top", fill="x")

# Add the title label in the header
title_label = Label(
    header_frame,
    text="Face Mask Detection",
    font=("Arial", 16, "bold"),
    fg="white",
    bg="#003087",
    justify="center"
)
title_label.pack(pady=10, fill="both", expand=True)

# Create a canvas for displaying the image
canvas = Canvas(root, bg="gray", highlightthickness=0)
canvas.pack(pady=10, padx=10)

# Create a button to select the image
btn = Button(
    root,
    text="Detect Mask",
    command=select_image,
    bg="#003087",
    fg="white",
    font=("Arial", 12),
    relief="flat",
    padx=10,
    pady=5
)
btn.pack(pady=5)

# Create a label to display the prediction results
result_label = Label(
    root,
    text="",
    font=("Helvetica", 14),
    fg="white",
    bg="gray",
    wraplength=500,
    justify="center"
)
result_label.pack(pady=10)

# Start the Tkinter main loop
root.mainloop()