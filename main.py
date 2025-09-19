import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical

import tkinter as tk
from PIL import Image, ImageDraw, ImageOps

# --- Part 1: Train the Neural Network (only if model file doesn't exist) ---

def train_model():
    """
    Trains a Convolutional Neural Network (CNN) on the MNIST dataset
    and saves it to a file.
    """
    print("Loading MNIST dataset...")
    # Load the data, split between train and test sets
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print("Preprocessing data...")
    # Reshape data to fit the model input (28x28 pixels, 1 color channel)
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
    
    # Normalize pixel values from 0-255 to 0-1
    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32') / 255

    # One-hot encode the labels (e.g., 5 -> [0,0,0,0,0,1,0,0,0,0])
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    print("Building the CNN model...")
    model = Sequential([
        # Convolutional layer: 32 filters, 3x3 kernel size
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        # Max pooling layer to reduce dimensions
        MaxPooling2D(pool_size=(2, 2)),
        # Flatten the 2D feature maps to a 1D vector
        Flatten(),
        # Fully connected dense layer
        Dense(128, activation='relu'),
        # Output layer with 10 units (for digits 0-9) and softmax activation
        Dense(10, activation='softmax')
    ])

    # Compile the model with an optimizer, loss function, and metric
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    print("Training the model... (This may take a few minutes)")
    # Train the model
    model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=5)

    print("Saving model to 'mnist_model.h5'...")
    model.save('mnist_model.h5')
    return model

# --- Part 2: GUI Application for Drawing and Prediction ---

class DigitRecognizerApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Handwritten Digit Recognizer")
        
        # --- Configure UI Elements ---
        self.canvas = tk.Canvas(root, width=280, height=280, bg='white', cursor='cross')
        self.canvas.pack(pady=10)

        self.label = tk.Label(root, text="Draw a digit (0-9)", font=("Helvetica", 16))
        self.label.pack()

        self.predict_button = tk.Button(root, text="Predict", command=self.predict_digit)
        self.predict_button.pack(side=tk.LEFT, padx=10, pady=10)

        self.clear_button = tk.Button(root, text="Clear", command=self.clear_canvas)
        self.clear_button.pack(side=tk.RIGHT, padx=10, pady=10)

        # --- Setup Canvas and Image for Drawing ---
        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)
        
        self.canvas.bind("<B1-Motion>", self.paint)

    def paint(self, event):
        """Draw on the canvas when the left mouse button is held down."""
        x1, y1 = (event.x - 5), (event.y - 5)
        x2, y2 = (event.x + 5), (event.y + 5)
        # Draw on the tkinter canvas
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", width=10)
        # Draw on the Pillow image
        self.draw.ellipse([x1, y1, x2, y2], fill="black", width=10)

    def clear_canvas(self):
        """Clear the canvas and the image."""
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill="white")
        self.label.config(text="Draw a digit (0-9)")

    def predict_digit(self):
        """Predict the digit drawn on the canvas."""
        # The model expects a 28x28 grayscale image, so we process our drawing
        
        # 1. Invert colors (model was trained on white digits, black background)
        img = ImageOps.invert(self.image)
        
        # 2. Resize to 28x28 using anti-aliasing for better quality
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        
        # 3. Convert image to a numpy array and normalize
        img_array = np.array(img).astype('float32') / 255.0
        
        # 4. Reshape the array to match the model's input shape (1, 28, 28, 1)
        img_array = img_array.reshape(1, 28, 28, 1)

        # 5. Make the prediction
        prediction = self.model.predict(img_array)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        # 6. Update the label with the result
        self.label.config(text=f"Predicted Digit: {digit}\nConfidence: {confidence:.2f}%")


# --- Main execution block ---
if __name__ == "__main__":
    model_file = 'mnist_model.h5'
    
    if os.path.exists(model_file):
        print(f"Loading existing model from '{model_file}'...")
        # Load the pre-trained model if it exists
        model = load_model(model_file)
    else:
        # If the model file doesn't exist, train it
        print("Model not found. Starting training process...")
        model = train_model()

    # Create and run the Tkinter GUI application
    root = tk.Tk()
    app = DigitRecognizerApp(root, model)
    root.mainloop()