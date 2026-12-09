"""Local task input and selected-object overlays."""
from functools import partial
from html import escape
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs

from .report import page, picture
from .task_perception import parse_task, save_prediction


def serve(detector, image, args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    image.save(output / "preview.png")
    counter = 0

    def form(instruction):
        return (f'<form method="post"><label>Task <input name="instruction" size="57" '
                f'maxlength="160" value="{escape(instruction)}" required></label> '
                '<button>Highlight objects</button></form>'
                '<p>Supported objects are alphabet soup, milk, butter, cream cheese, and basket.</p>')

    class Handler(SimpleHTTPRequestHandler):
        def send_page(self, body, status=200):
            content = page("LIBERO task perception", body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send_page(form(args.instruction) + picture("preview.png", "Input image"))
            else:
                super().do_GET()

        def do_POST(self):
            nonlocal counter
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.path != "/" or not 0 < length < 4096:
                    raise ValueError("Invalid task form.")
                instruction = parse_qs(self.rfile.read(length).decode())["instruction"][0]
                if len(instruction) > 160:
                    raise ValueError("Enter a task of 160 characters or fewer.")
                targets = parse_task(instruction)
            except (ValueError, KeyError) as exc:
                self.send_page(form(args.instruction) + f"<p>{escape(str(exc))}</p>", 400)
                return
            detections = detector.predict(image, instruction, args.threshold)
            counter += 1
            folder = output / f"{counter:03d}"
            save_prediction(folder, image, instruction, detections)
            names = [row["label"] for row in detections]
            shown = ", ".join(f"{i}. {label}" for i, label in enumerate(names, 1))
            missing = ", ".join(label for label in targets if label not in names)
            body = (f'<p>{escape(shown)}</p>' if shown else "") + (
                f'<p>Could not localize {escape(missing)} confidently.</p>' if missing else "")
            self.send_page(form(instruction) + body +
                           picture(f"{folder.name}/selected.png", "Selected task objects") +
                           f'<p><a href="{folder.name}/result.json">Box coordinates and scores</a></p>')

    with HTTPServer(("127.0.0.1", args.port), partial(Handler, directory=output)) as server:
        print(f"Open http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
