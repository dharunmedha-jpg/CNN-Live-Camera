
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image, ImageTk
from datetime import datetime
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)

print("TensorFlow imports successful!")

import os

# =====================================================
# CONFIGURATION
# =====================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CAPTURE_FOLDER = "captures"

os.makedirs(CAPTURE_FOLDER, exist_ok=True)

# =====================================================
# LOAD CNN MODEL
# =====================================================

print("Loading MobileNetV2...")

model = MobileNetV2(weights="imagenet")

feature_model = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer(
        "block_1_expand_relu"
    ).output
)

print("MobileNetV2 loaded successfully!")

# =====================================================
# MAIN APPLICATION
# =====================================================

class LiveCameraStudio:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Live Camera AI & CNN Studio"
        )

        self.root.geometry("1350x900")
        self.root.configure(bg="#171c27")

        self.camera = None

        self.current_frame = None
        self.processed_frame = None

        self.operation = "Original"

        self.brightness = 0

        self.history = []

        self.after_id = None

        self.create_interface()

        self.start_camera()

    # =================================================
    # GUI
    # =================================================

    def create_interface(self):

        title = tk.Label(
            self.root,
            text="LIVE CAMERA AI & CNN STUDIO",
            font=("Arial", 23, "bold"),
            bg="#171c27",
            fg="#00e5ff"
        )

        title.pack(pady=12)

        main = tk.Frame(
            self.root,
            bg="#171c27"
        )

        main.pack(
            fill="both",
            expand=True,
            padx=12
        )

        # VIDEO DISPLAY

        video_frame = tk.Frame(
            main,
            bg="#252d3b"
        )

        video_frame.pack(
            side="left",
            padx=8,
            pady=8
        )

        self.video_label = tk.Label(
            video_frame,
            bg="black",
            width=640,
            height=480
        )

        self.video_label.pack(padx=5, pady=5)

        # CONTROLS

        controls = tk.Frame(
            main,
            bg="#252d3b"
        )

        controls.pack(
            side="right",
            fill="y",
            padx=8,
            pady=8
        )

        tk.Label(
            controls,
            text="IMAGE PROCESSING",
            font=("Arial", 14, "bold"),
            bg="#252d3b",
            fg="white"
        ).pack(pady=8)

        operations = [
            "Original",
            "Grayscale",
            "Gaussian Blur",
            "Median Blur",
            "Canny Edge",
            "Sobel Edge",
            "Threshold",
            "Adaptive Threshold",
            "Sharpen",
            "Histogram",
            "Negative",
            "Brightness"
        ]

        for op in operations:

            tk.Button(
                controls,
                text=op,
                width=23,
                command=lambda x=op: self.set_operation(x)
            ).pack(pady=2)

        tk.Label(
            controls,
            text="BRIGHTNESS",
            bg="#252d3b",
            fg="white"
        ).pack(pady=(10, 0))

        self.brightness_slider = tk.Scale(
            controls,
            from_=-100,
            to=100,
            orient="horizontal",
            command=self.update_brightness,
            bg="#252d3b",
            fg="white",
            highlightthickness=0
        )

        self.brightness_slider.pack()

        # =================================================
        # CNN PANEL
        # =================================================

        cnn_panel = tk.Frame(
            self.root,
            bg="#252d3b"
        )

        cnn_panel.pack(
            fill="x",
            padx=15,
            pady=8
        )

        tk.Label(
            cnn_panel,
            text="10 CNN METHODS",
            font=("Arial", 15, "bold"),
            bg="#252d3b",
            fg="#00e5ff"
        ).pack(pady=6)

        cnn_methods = [
            "Conv2D",
            "ReLU",
            "MaxPooling2D",
            "AveragePooling2D",
            "BatchNormalization",
            "Dropout",
            "Flatten",
            "Dense",
            "GlobalAveragePooling2D",
            "Softmax"
        ]

        self.cnn_method = tk.StringVar(
            value="Conv2D"
        )

        ttk.Combobox(
            cnn_panel,
            textvariable=self.cnn_method,
            values=cnn_methods,
            state="readonly",
            width=30
        ).pack(pady=5)

        tk.Button(
            cnn_panel,
            text="RUN SELECTED CNN METHOD",
            command=self.run_cnn_method,
            bg="#007c91",
            fg="white",
            font=("Arial", 10, "bold")
        ).pack(pady=6)

        # =================================================
        # BOTTOM BUTTONS
        # =================================================

        bottom = tk.Frame(
            self.root,
            bg="#171c27"
        )

        bottom.pack(pady=10)

        buttons = [
            ("Capture Image", self.capture_image),
            ("CNN Feature Maps", self.show_features),
            ("AI Classification", self.classify_image),
            ("Export History", self.export_history),
            ("Stop Camera", self.stop_camera),
            ("Start Camera", self.start_camera)
        ]

        for text, command in buttons:

            tk.Button(
                bottom,
                text=text,
                command=command,
                font=("Arial", 9, "bold"),
                padx=8,
                pady=7
            ).pack(side="left", padx=4)

        self.status = tk.Label(
            self.root,
            text="Initializing...",
            font=("Arial", 11),
            bg="#171c27",
            fg="#00ff99"
        )

        self.status.pack(pady=5)

    # =================================================
    # CAMERA
    # =================================================

    def start_camera(self):

        if self.camera is not None:
            self.camera.release()

        self.camera = cv2.VideoCapture(CAMERA_INDEX)

        if not self.camera.isOpened():

            self.camera = None

            self.status.config(
                text="Camera not detected!"
            )

            return

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            FRAME_WIDTH
        )

        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            FRAME_HEIGHT
        )

        self.status.config(
            text="Camera running successfully"
        )

        self.update_frame()

    def update_frame(self):

        if self.camera is None:
            return

        ret, frame = self.camera.read()

        if not ret:

            self.status.config(
                text="Unable to read camera frame"
            )

            self.after_id = self.root.after(
                30,
                self.update_frame
            )

            return

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        self.current_frame = frame.copy()

        processed = self.process_frame(frame)

        self.processed_frame = processed.copy()

        rgb = cv2.cvtColor(
            processed,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        photo = ImageTk.PhotoImage(image=image)

        self.video_label.configure(image=photo)

        self.video_label.image = photo

        self.after_id = self.root.after(
            15,
            self.update_frame
        )

    # =================================================
    # IMAGE PROCESSING
    # =================================================

    def process_frame(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        if self.operation == "Original":

            result = frame.copy()

        elif self.operation == "Grayscale":

            result = cv2.cvtColor(
                gray,
                cv2.COLOR_GRAY2BGR
            )

        elif self.operation == "Gaussian Blur":

            result = cv2.GaussianBlur(
                frame,
                (15, 15),
                0
            )

        elif self.operation == "Median Blur":

            result = cv2.medianBlur(
                frame,
                9
            )

        elif self.operation == "Canny Edge":

            edges = cv2.Canny(
                gray,
                100,
                200
            )

            result = cv2.cvtColor(
                edges,
                cv2.COLOR_GRAY2BGR
            )

        elif self.operation == "Sobel Edge":

            sx = cv2.Sobel(
                gray,
                cv2.CV_64F,
                1,
                0
            )

            sy = cv2.Sobel(
                gray,
                cv2.CV_64F,
                0,
                1
            )

            magnitude = cv2.magnitude(
                sx,
                sy
            )

            magnitude = cv2.convertScaleAbs(
                magnitude
            )

            result = cv2.cvtColor(
                magnitude,
                cv2.COLOR_GRAY2BGR
            )

        elif self.operation == "Threshold":

            _, threshold = cv2.threshold(
                gray,
                127,
                255,
                cv2.THRESH_BINARY
            )

            result = cv2.cvtColor(
                threshold,
                cv2.COLOR_GRAY2BGR
            )

        elif self.operation == "Adaptive Threshold":

            threshold = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )

            result = cv2.cvtColor(
                threshold,
                cv2.COLOR_GRAY2BGR
            )

        elif self.operation == "Sharpen":

            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])

            result = cv2.filter2D(
                frame,
                -1,
                kernel
            )

        elif self.operation == "Histogram":

            hist = cv2.calcHist(
                [gray],
                [0],
                None,
                [256],
                [0, 256]
            )

            hist_image = np.zeros(
                (480, 640, 3),
                dtype=np.uint8
            )

            cv2.normalize(
                hist,
                hist,
                0,
                450,
                cv2.NORM_MINMAX
            )

            for x in range(1, 256):

                x1 = int((x - 1) * 640 / 256)
                x2 = int(x * 640 / 256)

                y1 = 450 - int(hist[x - 1][0])
                y2 = 450 - int(hist[x][0])

                cv2.line(
                    hist_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

            result = hist_image

        elif self.operation == "Negative":

            result = 255 - frame

        elif self.operation == "Brightness":

            result = cv2.convertScaleAbs(
                frame,
                alpha=1,
                beta=self.brightness
            )

        else:

            result = frame.copy()

        return result

    # =================================================
    # SELECT OPERATIONS
    # =================================================

    def set_operation(self, operation):

        self.operation = operation

        self.history.append({
            "Time": datetime.now(),
            "Operation": operation
        })

        self.status.config(
            text=f"Processing: {operation}"
        )

    def update_brightness(self, value):

        self.brightness = int(float(value))

        self.operation = "Brightness"

    # =================================================
    # CNN METHODS
    # =================================================

    def run_cnn_method(self):

        if self.current_frame is None:

            messagebox.showwarning(
                "CNN",
                "Camera frame not available"
            )

            return

        method = self.cnn_method.get()

        frame = cv2.cvtColor(
            self.current_frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (224, 224)
        )

        frame = frame.astype("float32") / 255.0

        image = np.expand_dims(
            frame,
            axis=0
        )

        inputs = tf.keras.Input(
            shape=(224, 224, 3)
        )

        x = tf.keras.layers.Conv2D(
            16,
            (3, 3),
            padding="same"
        )(inputs)

        if method == "Conv2D":

            output = x

        elif method == "ReLU":

            output = tf.keras.layers.ReLU()(x)

        elif method == "MaxPooling2D":

            output = tf.keras.layers.MaxPooling2D()(x)

        elif method == "AveragePooling2D":

            output = tf.keras.layers.AveragePooling2D()(x)

        elif method == "BatchNormalization":

            output = tf.keras.layers.BatchNormalization()(x)

        elif method == "Dropout":

            output = tf.keras.layers.Dropout(
                0.25
            )(x, training=True)

        elif method == "Flatten":

            output = tf.keras.layers.Flatten()(x)

        elif method == "Dense":

            flat = tf.keras.layers.Flatten()(x)

            output = tf.keras.layers.Dense(
                10
            )(flat)

        elif method == "GlobalAveragePooling2D":

            output = tf.keras.layers.GlobalAveragePooling2D()(x)

        elif method == "Softmax":

            flat = tf.keras.layers.GlobalAveragePooling2D()(x)

            dense = tf.keras.layers.Dense(
                10
            )(flat)

            output = tf.keras.layers.Softmax()(dense)

        cnn_model = tf.keras.Model(
            inputs,
            output
        )

        result = cnn_model.predict(
            image,
            verbose=0
        )

        self.history.append({
            "Time": datetime.now(),
            "Operation": f"CNN: {method}"
        })

        messagebox.showinfo(
            "CNN Method Result",
            f"Method: {method}\n\n"
            f"Output Shape: {result.shape}\n\n"
            f"First Output Values:\n"
            f"{result.flatten()[:10]}"
        )

        self.status.config(
            text=f"CNN method completed: {method}"
        )

    # =================================================
    # CNN FEATURE MAPS
    # =================================================

    def show_features(self):

        if self.current_frame is None:
            return

        frame = cv2.cvtColor(
            self.current_frame,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            frame,
            (224, 224)
        )

        image = np.expand_dims(
            image.astype("float32"),
            axis=0
        )

        image = preprocess_input(image)

        features = feature_model.predict(
            image,
            verbose=0
        )

        count = min(
            16,
            features.shape[-1]
        )

        fig, axes = plt.subplots(
            4,
            4,
            figsize=(9, 9)
        )

        for i, ax in enumerate(axes.flat):

            if i < count:

                ax.imshow(
                    features[0, :, :, i],
                    cmap="viridis"
                )

                ax.set_title(
                    f"Feature {i+1}"
                )

            ax.axis("off")

        plt.tight_layout()
        plt.show()

        self.history.append({
            "Time": datetime.now(),
            "Operation": "CNN Feature Maps"
        })

    # =================================================
    # MOBILENET CLASSIFICATION
    # =================================================

    def classify_image(self):

        if self.current_frame is None:
            return

        frame = cv2.cvtColor(
            self.current_frame,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            frame,
            (224, 224)
        )

        image = np.expand_dims(
            image.astype("float32"),
            axis=0
        )

        image = preprocess_input(image)

        self.status.config(
            text="AI classification running..."
        )

        self.root.update_idletasks()

        predictions = model.predict(
            image,
            verbose=0
        )

        results = decode_predictions(
            predictions,
            top=3
        )[0]

        output = "\n".join(
            f"{label}: {score * 100:.2f}%"
            for _, label, score in results
        )

        messagebox.showinfo(
            "AI Classification",
            output
        )

        self.history.append({
            "Time": datetime.now(),
            "Operation": "MobileNetV2 Classification"
        })

        self.status.config(
            text="Classification completed"
        )

    # =================================================
    # CAPTURE IMAGE
    # =================================================

    def capture_image(self):

        if self.processed_frame is None:
            return

        filename = datetime.now().strftime(
            "capture_%Y%m%d_%H%M%S.png"
        )

        path = os.path.join(
            CAPTURE_FOLDER,
            filename
        )

        cv2.imwrite(
            path,
            self.processed_frame
        )

        messagebox.showinfo(
            "Capture",
            f"Image saved successfully:\n{path}"
        )

    # =================================================
    # EXPORT HISTORY
    # =================================================

    def export_history(self):

        if not self.history:

            messagebox.showwarning(
                "History",
                "No history available"
            )

            return

        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[
                ("CSV Files", "*.csv")
            ]
        )

        if filename:

            df = pd.DataFrame(
                self.history
            )

            df.to_csv(
                filename,
                index=False
            )

            messagebox.showinfo(
                "Export",
                "History exported successfully!"
            )

    # =================================================
    # STOP CAMERA
    # =================================================

    def stop_camera(self):

        if self.after_id is not None:

            self.root.after_cancel(
                self.after_id
            )

            self.after_id = None

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.video_label.config(
            image=""
        )

        self.video_label.image = None

        self.current_frame = None
        self.processed_frame = None

        self.status.config(
            text="Camera stopped"
        )

    # =================================================
    # CLOSE APPLICATION
    # =================================================

    def close(self):

        self.stop_camera()

        self.root.destroy()


# =====================================================
# START APPLICATION
# =====================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = LiveCameraStudio(root)

    root.protocol(
        "WM_DELETE_WINDOW",
        app.close
    )

    root.mainloop()
