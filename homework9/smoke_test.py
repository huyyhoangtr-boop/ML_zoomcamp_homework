import json

from lambda_function import lambda_handler

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"

direct = lambda_handler({"image_url": SAMPLE_URL}, None)
gateway = lambda_handler({"body": json.dumps({"image_url": SAMPLE_URL})}, None)

for name, response in [("direct", direct), ("api_gateway", gateway)]:
    assert response["statusCode"] == 200, response
    body = json.loads(response["body"])
    assert 0.0 <= body["straight_probability"] <= 1.0
    assert isinstance(body["straight"], bool)
    print(name, body)

print("smoke test passed")
