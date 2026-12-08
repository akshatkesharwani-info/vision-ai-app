Run the API on your laptop:
pip install -r requirements.txt
uvicorn main:app --port 8000
Then open http://localhost:8000/docs and upload an image to /predict

Run the web demo:
python app.py

Docker:
docker build -t vision-ai-app .
docker run -p 8000:8000 vision-ai-app

Hugging Face Space (free): create a new Gradio Space and upload app.py, model_def.py, model.pt, classes.json and requirements.txt
