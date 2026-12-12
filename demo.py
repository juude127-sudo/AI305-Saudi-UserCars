"""Send the two project examples to a running FastAPI or Docker instance."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base-url", default="http://127.0.0.1:8000")
args = parser.parse_args()
sample = json.loads(Path(__file__).with_name("demo_requests.json").read_text(encoding="utf-8"))

for route, body in sample.items():
    request = Request(args.base_url.rstrip("/") + route,
                      data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"},
                      method="POST")
    with urlopen(request, timeout=10) as response:
        data = json.load(response)
        print(response.status, route, json.dumps(data))
        if response.status != 200:
            raise RuntimeError(f"{route} did not return HTTP 200")
