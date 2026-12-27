import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from docintel.config import Settings, get_embeddings
from docintel.index import HybridIndex


INDEX = None
EMBEDDINGS = None


def get_index():
    global INDEX, EMBEDDINGS
    if INDEX is None:
        EMBEDDINGS = get_embeddings(Settings())
        INDEX = HybridIndex.load(Settings().index_dir, EMBEDDINGS)
    return INDEX


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>DocIntel</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #f4f7fb; color: #172033; font-family: system-ui, sans-serif; }
    main { max-width: 860px; margin: 48px auto; padding: 0 20px; }
    h1 { margin-bottom: 6px; }
    .sub { color: #667085; margin-bottom: 28px; }
    form { display: flex; gap: 10px; }
    input { flex: 1; border: 1px solid #ccd4e0; border-radius: 8px; padding: 12px 14px; font-size: 16px; }
    button { border: 0; border-radius: 8px; padding: 12px 18px; background: #315efb; color: white; font-weight: 700; }
    button:disabled { opacity: .6; }
    #result { margin-top: 24px; }
    .card { background: white; border: 1px solid #e4e9f2; border-radius: 10px; padding: 16px; margin: 10px 0; }
    .source { color: #667085; font-size: 13px; margin-bottom: 8px; }
    pre { white-space: pre-wrap; font-family: inherit; margin: 0; line-height: 1.55; }
  </style>
</head>
<body>
<main>
  <h1>DocIntel</h1>
  <div class="sub">Search the indexed document corpus</div>
  <form id="form">
    <input id="question" name="question" placeholder="Ask about the documents..." autocomplete="off" required>
    <button id="submit" type="submit">Search</button>
  </form>
  <div id="result"></div>
</main>
<script>
  const form = document.getElementById("form");
  const question = document.getElementById("question");
  const submit = document.getElementById("submit");
  const result = document.getElementById("result");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    submit.disabled = true;
    result.textContent = "Searching...";
    const response = await fetch("/api/search", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: question.value})
    });
    const data = await response.json();
    result.innerHTML = "";
    if (!data.results.length) {
      result.textContent = "NOT FOUND";
    } else {
      data.results.forEach((item, index) => {
        const card = document.createElement("div");
        card.className = "card";
        const source = document.createElement("div");
        source.className = "source";
        source.textContent = `[${index + 1}] ${item.source}`;
        const text = document.createElement("pre");
        text.textContent = item.text;
        card.append(source, text);
        result.append(card);
      });
    }
    submit.disabled = false;
  });
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            self.send_json(200, {"status": "ok"})
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlparse(self.path).path != "/api/search":
            self.send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length))
            question = str(payload.get("question", "")).strip()
            if not question:
                self.send_json(400, {"error": "question is required"})
                return
            ids = get_index().hybrid(question, 5)
            results = []
            for chunk_id in ids:
                chunk = INDEX.chunks[chunk_id]
                meta = chunk["meta"]
                results.append({
                    "text": chunk["text"],
                    "source": f"{meta['source']} page={meta['page']} row={meta['row']}",
                })
            self.send_json(200, {"results": results})
        except Exception as exc:
            self.send_json(500, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    print("DocIntel listening at http://localhost:8000")
    server.serve_forever()
