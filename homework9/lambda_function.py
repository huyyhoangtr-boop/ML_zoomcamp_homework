import json
import os

import onnxruntime as ort

from preprocessing import download_image, prepare_image

MODEL_PATH = os.environ.get("MODEL_PATH", "hair_classifier_v1.onnx")

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def predict(url):
    tensor = prepare_image(download_image(url))
    probability = float(session.run([output_name], {input_name: tensor})[0].reshape(-1)[0])
    return {"straight_probability": probability, "straight": probability >= 0.5}


def parse_event(event):
    if isinstance(event, dict) and "body" in event:
        body = event["body"]
        if isinstance(body, str):
            body = json.loads(body or "{}")
        return body or {}
    return event or {}


def lambda_handler(event, context):
    try:
        payload = parse_event(event)
        url = payload.get("image_url") or payload.get("url")
        if not url:
            return {"statusCode": 400, "headers": {"Content-Type": "application/json"}, "body": json.dumps({"error": "image_url is required"})}
        result = predict(url)
        return {"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": json.dumps(result)}
    except Exception as exc:
        return {"statusCode": 500, "headers": {"Content-Type": "application/json"}, "body": json.dumps({"error": str(exc)})}
