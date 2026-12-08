import io, json, time
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from model_def import load_model, predict_image

class_names = json.load(open("classes.json"))
model = load_model("model.pt", len(class_names))

app = FastAPI(title="Vision AI App")
stats = {"requests": 0, "rejected": 0, "total_ms": 0.0}


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(class_names)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 2 * 1024 * 1024:
        stats["rejected"] += 1
        raise HTTPException(status_code=413, detail="image is bigger than 2 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        stats["rejected"] += 1
        raise HTTPException(status_code=400, detail="this file is not a readable image")
    t = time.time()
    result = predict_image(model, img, class_names)
    ms = (time.time() - t) * 1000
    stats["requests"] += 1
    stats["total_ms"] += ms
    result["latency_ms"] = round(ms, 2)
    return result


@app.get("/metrics")
def metrics():
    avg = stats["total_ms"] / stats["requests"] if stats["requests"] > 0 else 0.0
    return {"requests": stats["requests"], "rejected": stats["rejected"], "avg_latency_ms": round(avg, 2)}
