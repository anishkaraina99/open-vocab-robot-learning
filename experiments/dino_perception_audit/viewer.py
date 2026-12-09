"""A loopback-only prompt form backed by one loaded detector."""
from argparse import ArgumentTypeError
from functools import partial
from html import escape
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs

from .audit import probability, run_query
from .report import page, picture, save_report


def serve(detector, frame, args, output, references):
    reports = []
    frame.image.save(output / "preview.png")
    def form(query="alphabet soup", box=args.box_threshold, text=args.text_threshold, shown=args.show):
        return f"""<p>{escape(detector.metadata["model_id"])} · {escape(args.device)}</p>
<form method="post">
<label>Query <input name="query" size="42" maxlength="200" value="{escape(query)}" required></label>
<label>Box threshold <input name="box" type="number" min="0" max="1" step="any"
value="{box}" required></label>
<label>Text threshold <input name="text" type="number" min="0" max="1" step="any"
value="{text}" required></label>
<label>Overlay boxes <input name="show" type="number" min="1" max="900" value="{shown}" required></label>
<button>Run detection</button></form>"""

    class Handler(SimpleHTTPRequestHandler):
        def send_page(self, body, status=200):
            content = page("Grounding DINO prompt viewer", body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send_page(form() + picture("preview.png", "Detector input"))
                return
            super().do_GET()

        def do_POST(self):
            if self.path != "/" or not 0 < int(self.headers.get("Content-Length", "0")) <= 4096:
                self.send_error(400)
                return
            fields = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
            try:
                prompt = fields["query"][0].strip()
                box, text = probability(fields["box"][0]), probability(fields["text"][0])
                shown = int(fields["show"][0])
                if not prompt or len(prompt) > 200 or not 1 <= shown <= 900:
                    raise ValueError("Use a prompt of 1 to 200 characters and show 1 to 900 boxes.")
            except (ArgumentTypeError, ValueError, KeyError) as exc:
                self.send_page(form() + f"<p>{escape(str(exc))}</p>", 400)
                return
            folder = output / f"{len(reports) + 1:03d}"
            result = run_query(detector, frame, prompt, box, text, shown, folder, references,
                               args.target, experiment="interactive")
            reports.append((folder, "interactive", result))
            save_report(output, reports)
            rel = folder.name
            self.send_page(form(prompt, box, text, shown) +
                           f'<h2>{escape(prompt)}</h2><p>{len(result["detections"])} proposals · '
                           f'<a href="{rel}/review.html">Candidate crops and scores</a> · '
                           '<a href="report.html">Session report</a></p><div class="grid">' +
                           picture(f"{rel}/top_box.png", "Highest-confidence box") +
                           picture(f"{rel}/top_candidates.png", "Top candidate boxes") + "</div>")

    with HTTPServer(("127.0.0.1", args.port), partial(Handler, directory=output)) as server:
        print(f"Open http://127.0.0.1:{args.port}/ · output {output.resolve()}", flush=True)
        server.serve_forever()
