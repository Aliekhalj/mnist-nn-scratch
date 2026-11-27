
import tkinter as tk
from PIL import Image, ImageDraw

from mnist_nn.model import NeuralNetwork
from mnist_nn.preprocessing import preprocess_image


class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer")
        self.root.resizable(False, False)

        self.canvas_size = 280
        self.brush_size = 18

        # Load the trained model once
        self.model = NeuralNetwork()
        self.model.load("models/mnist_model.npz")

        # Pillow image: this is what we actually feed to the model
        self.drawing_image = Image.new(
            "L", (self.canvas_size, self.canvas_size), 0
        )
        self.image_draw = ImageDraw.Draw(self.drawing_image)

        self.last_x: int | None = None
        self.last_y: int | None = None
        self.is_drawing = False
        self.prediction_job = None

        # Main layout
        main_frame = tk.Frame(root)
        main_frame.pack(padx=15, pady=15)

        # Drawing canvas
        self.canvas = tk.Canvas(
            main_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            highlightthickness=1,
            highlightbackground="gray"
        )
        self.canvas.grid(row=0, column=0, padx=(0, 20))

        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.continue_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        # Results panel
        results_frame = tk.Frame(main_frame)
        results_frame.grid(row=0, column=1, sticky="n")

        tk.Label(
            results_frame,
            text="Prediction",
            font=("Arial", 14, "bold")
        ).pack(pady=(0, 10))

        self.prediction_label = tk.Label(
            results_frame,
            text="?",
            font=("Arial", 48, "bold")
        )
        self.prediction_label.pack()

        self.confidence_label = tk.Label(
            results_frame,
            text="Draw a digit",
            font=("Arial", 10)
        )
        self.confidence_label.pack(pady=(0, 15))

        tk.Label(
            results_frame,
            text="Class probabilities",
            font=("Arial", 10, "bold")
        ).pack(anchor="w", pady=(0, 5))

        self.probability_rows = []

        for digit in range(10):
            row = tk.Frame(results_frame)
            row.pack(fill="x", pady=2)

            tk.Label(row, text=str(digit), width=2).pack(side="left")

            bar = tk.Canvas(
                row,
                width=150,
                height=14,
                bg="#dddddd",
                highlightthickness=0
            )
            bar.pack(side="left", padx=5)

            bar_id = bar.create_rectangle(
                0, 0, 0, 14,
                fill="#3984d6",
                outline=""
            )

            percentage = tk.Label(row, text="0.0%", width=7)
            percentage.pack(side="left")

            self.probability_rows.append(
                (bar, bar_id, percentage)
            )

        # Clear button
        self.clear_button = tk.Button(
            root,
            text="Clear",
            width=15,
            command=self.clear_canvas
        )
        self.clear_button.pack(pady=(0, 15))

    def start_stroke(self, event):
        self.is_drawing = True
        self.last_x = event.x
        self.last_y = event.y

        radius = self.brush_size // 2

        self.canvas.create_oval(
            event.x - radius,
            event.y - radius,
            event.x + radius,
            event.y + radius,
            fill="white",
            outline="white"
        )

        self.image_draw.ellipse(
            (
                event.x - radius,
                event.y - radius,
                event.x + radius,
                event.y + radius
            ),
            fill=255
        )

        self.schedule_prediction()

    def continue_stroke(self, event):
        if self.last_x is None or self.last_y is None:
            return

        last_x: int = self.last_x
        last_y: int = self.last_y

        self.canvas.create_line(
            last_x,
            last_y,
            event.x,
            event.y,
            fill="white",
            width=self.brush_size,
            capstyle=tk.ROUND,
            smooth=True
        )

        self.image_draw.line(
            (last_x, last_y, event.x, event.y),
            fill=255,
            width=self.brush_size
        )

        radius = self.brush_size // 2
        self.image_draw.ellipse(
            (
                event.x - radius,
                event.y - radius,
                event.x + radius,
                event.y + radius
            ),
            fill=255
        )

        self.last_x = event.x
        self.last_y = event.y

        self.schedule_prediction()

    def end_stroke(self, event):
        self.is_drawing = False
        self.last_x = None
        self.last_y = None

        self.schedule_prediction()

    def schedule_prediction(self):
        # Avoid scheduling multiple simultaneous predictions
        if self.prediction_job is None:
            self.prediction_job = self.root.after(
                80, self.update_prediction
            )

    def update_prediction(self):
        self.prediction_job = None

        if self.drawing_image.getbbox() is None:
            return

        X = preprocess_image(self.drawing_image)

        predicted_labels, probabilities = self.model.predict(X)

        predicted_digit = predicted_labels[0]
        confidence = probabilities[predicted_digit, 0]

        self.prediction_label.config(text=str(predicted_digit))
        self.confidence_label.config(
            text=f"Confidence: {confidence * 100:.2f}%"
        )

        # Update all ten probability bars
        for digit, (bar, bar_id, percentage) in enumerate(
            self.probability_rows
        ):
            probability = probabilities[digit, 0]
            bar_width = int(probability * 150)

            bar.coords(bar_id, 0, 0, bar_width, 14)
            percentage.config(text=f"{probability * 100:.1f}%")

        # Keep updating while the mouse button is held
        if self.is_drawing:
            self.schedule_prediction()

    def clear_canvas(self):
        if self.prediction_job is not None:
            self.root.after_cancel(self.prediction_job)
            self.prediction_job = None

        self.canvas.delete("all")
        self.image_draw.rectangle(
            (0, 0, self.canvas_size, self.canvas_size),
            fill=0
        )

        self.prediction_label.config(text="?")
        self.confidence_label.config(text="Draw a digit")

        for bar, bar_id, percentage in self.probability_rows:
            bar.coords(bar_id, 0, 0, 0, 14)
            percentage.config(text="0.0%")


def main():
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()