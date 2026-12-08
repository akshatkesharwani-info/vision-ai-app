import json
import gradio as gr
from model_def import load_model, predict_image

class_names = json.load(open("classes.json"))
model = load_model("model.pt", len(class_names))


def predict_for_ui(image):
    if image is None:
        return {}, "Please upload an image"
    result = predict_image(model, image, class_names)
    scores = {}
    for item in result["top3"]:
        scores[item["class"]] = item["probability"]
    return scores, "Decision: " + result["decision"] + " (confidence " + str(result["confidence"]) + ")"


demo = gr.Interface(
    fn=predict_for_ui,
    inputs=gr.Image(type="pil", label="Upload a clothing image (dark background works best)"),
    outputs=[gr.Label(num_top_classes=3, label="Top 3"), gr.Textbox(label="Result")],
    title="Fashion Vision AI",
    description="Small CNN trained on Fashion-MNIST with an Other class for non-clothing images.",
)

if __name__ == "__main__":
    demo.launch()
