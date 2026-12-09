"""Save visual evidence and machine-readable detector results."""
import argparse
import csv
from html import escape
import json
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = ("#12e0ac", "#ffb455", "#72baff", "#f68ed1", "#ffe172", "#d4adff")


def canvas(image, longest=700):
    scale = longest / max(image.size)
    return image.resize(tuple(max(1, round(dim * scale)) for dim in image.size),
                        Image.Resampling.NEAREST)


def overlay(image, rows, path, *, reference=None):
    view = canvas(image)
    draw = ImageDraw.Draw(view)
    sx, sy = view.width / image.width, view.height / image.height
    font = ImageFont.load_default(size=17)
    for row in reversed(rows):
        color = COLORS[(row["rank"] - 1) % len(COLORS)]
        x1, y1, x2, y2 = row["box_xyxy"]
        x1, y1, x2, y2 = (round(x1 * sx), round(y1 * sy),
                          round(x2 * sx), round(y2 * sy))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = str(row["rank"]) if row["score"] is None else f'{row["rank"]}  {row["score"]:.3f}'
        width = ceil(draw.textlength(label, font=font)) + 10
        left = max(0, min(view.width - width, x1))
        top = max(0, y1 - 24)
        draw.rectangle((left, top, left + width, top + 22), fill="#142232")
        draw.text((left + 5, top), label, font=font, fill=color)
    if reference:
        x1, y1, x2, y2 = reference["box_xyxy"]
        draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=COLORS[0], width=3)
    elif not rows:
        draw.rectangle((0, 0, view.width, 28), fill="#142232")
        draw.text((6, 4), "No retained detections", font=font, fill="white")
    view.save(path)


def save_query(folder, frame, result):
    folder.mkdir()
    frame.raw.save(folder / "stored_rgb.png")
    frame.image.save(folder / "rgb.png")
    rows = result["detections"]
    overlay(frame.image, rows[:1], folder / "top_box.png")
    overlay(frame.image, rows[:result["displayed_proposals"]], folder / "top_candidates.png")
    if result["verification"].get("reference"):
        overlay(frame.image, [], folder / "reference.png",
                reference=result["verification"]["reference"])
    crops = folder / "crops"
    crops.mkdir()
    for row in rows:
        x1, y1, x2, y2 = row["box_xyxy"]
        coords = floor(x1), floor(y1), ceil(x2), ceil(y2)
        if x1 < x2 and y1 < y2:
            path = f'crops/{row["rank"]:03d}.png'
            frame.image.crop(coords).save(folder / path)
            row["crop"] = path
        else:
            row["crop"] = None
    (folder / "detections.json").write_text(json.dumps(result, indent=2))


def page(title, body):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<style>
body {{margin: 32px auto; padding: 0 20px; max-width: 1400px; color:#182537;
       font: 16px/1.55 system-ui; background:#f4f7fb}}
a {{color:#14579c}} h1,h2,h3 {{line-height:1.18}} input,button {{font:inherit; padding:6px}}
table {{border-collapse:collapse;width:100%;background:white}}
td,th {{border-bottom:1px solid #dce5ee;padding:8px;text-align:left;vertical-align:top}}
th {{background:#e5edf6}} img {{max-width:100%;image-rendering:pixelated}}
.grid {{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}}
figure,article {{margin:0 0 15px;padding:14px;background:white;border:1px solid #dce5ee}}
figure img {{display:block;width:100%;height:240px;object-fit:contain;background:#172331}}
.crops img {{height:155px}} .scroll {{overflow:auto}}
</style><main><h1>{escape(title)}</h1>{body}</main></html>"""


def picture(path, caption):
    return (f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{escape(caption)}"></a>'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def save_report(output, reports):
    summaries, table = [], []
    for folder, group, result in reports:
        source = result["input"]
        detections = result["detections"]
        top = next(iter(detections), {})
        checked = result["verification"]
        rank, score = checked.get("rank"), checked.get("score")
        phrase_position = {}
        if checked.get("matching_query_indices"):
            matched = set(checked["matching_query_indices"])
            phrase_position = {
                phrase: next(i for i, query_id in enumerate(order, 1) if query_id in matched)
                for phrase, order in result["phrase_ranked_query_indices"].items()
            }
        observation = {
            "manual verification needed": "Check candidate identity against the image.",
            "no retained match": "No retained box reached IoU 0.50 against the reference.",
            "matched": "Top box matches the reference." if rank == 1 else
                       "Target proposal is present below the top box.",
        }[checked["status"]]
        basket = checked if checked["target"] == "basket" else result.get(
            "verification_by_target", {}).get("basket", {})
        rel = folder.relative_to(output).as_posix()
        row = dict(run=rel, experiment=group, source=source.get("image", source.get("dataset")),
                   task=source.get("task"), demo=source.get("demo"), frame=source.get("frame"),
                   orientation=source["orientation"], rgb_sha256=source["rgb_sha256"],
                   model=result["model"], revision=result["revision"], query=result["query"],
                   box_threshold=result["box_threshold"], text_threshold=result["text_threshold"],
                   candidates=len(detections), top_label=top.get("label"), top_score=top.get("score"),
                   top_box_xyxy=top.get("box_xyxy"), target=checked["target"], verification=checked["status"],
                   target_rank=rank, target_score=score, best_iou=checked.get("best_iou"),
                   target_phrase_ranks=phrase_position, basket_rank=basket.get("rank"),
                   basket_score=basket.get("score"), forward_ms=round(result["forward_ms"], 2),
                   reused_forward=result["reused_forward"],
                   postprocess_ms=round(result["postprocess_ms"], 2), observation=observation)
        summaries.append(row)
        def formatted(value):
            return f"{value:.3f}" if isinstance(value, float) else str(value if value is not None else "—")

        values = (group, source.get("demo", ""), source.get("frame", ""), source["orientation"],
                  result["model"], result["query"], result["box_threshold"], result["text_threshold"],
                  len(detections), top.get("label") or "—", top.get("score"), rank, score,
                  row["forward_ms"], "yes" if row["reused_forward"] else "no", observation)
        table.append(f'<tr><td><a href="{rel}/review.html">{rel}</a></td>' +
                     "".join(f"<td>{escape(formatted(value))}</td>" for value in values) + "</tr>")
        cards = "".join(picture(candidate["crop"], f'#{candidate["rank"]} · {candidate["score"]:.4f} · '
                                f'{candidate["label"] or "empty phrase"}')
                        for candidate in detections if candidate["crop"])
        refs = ""
        if checked.get("reference"):
            refs = f'<p>Evaluation box {escape(str(checked["reference"]["box_xyxy"]))} · '
            refs += f'Best IoU {checked["best_iou"]:.3f} · {escape(str(phrase_position))}</p>'
        detail = (f'<p>{escape(observation)} {len(detections)} of {result["query_count"]} decoder queries '
                  f'passed the box threshold. <a href="detections.json">All boxes, scores and tokens</a></p>'
                  '<div class="grid">' + picture("rgb.png", "Detector input") +
                  picture("top_box.png", "Highest-confidence box") +
                  picture("top_candidates.png", "Top candidate boxes") +
                  (picture("reference.png", "Evaluation reference") if refs else "") + "</div>" + refs +
                  f'<h2>Candidate crops</h2><div class="grid crops">{cards}</div>')
        (folder / "review.html").write_text(page(f'{result["model"].title()} · {result["query"]}', detail))

    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2))
    headers = ("Run", "Experiment", "Demo", "Frame", "Orientation", "Model", "Query", "Box", "Text",
               "Count", "Top phrase", "Top score", "Target rank", "Target score", "Forward ms",
               "Reused", "Observation")
    findings = '<a href="findings.html">Findings</a> · ' if (output / "findings.html").is_file() else ""
    body = (f'<p>{findings}<a href="summary.csv">CSV</a> · <a href="summary.json">JSON</a>. '
            'Select a run to inspect its input, overlays, crops and token scores.</p>'
            '<p>Forward time includes input preparation and transfer back to CPU. A reused forward '
            'shares the original model pass across box thresholds.</p>'
            '<div class="scroll"><table><thead><tr>' +
            "".join(f"<th>{label}</th>" for label in headers) + "</tr></thead><tbody>" +
            "".join(table) + "</tbody></table></div>")
    (output / "report.html").write_text(page("Grounding DINO perception audit", body))


def main():
    parser = argparse.ArgumentParser(description="Combine all completed runs below one audit folder.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports = []
    for path in sorted(args.output.glob("**/detections.json")):
        result = json.loads(path.read_text())
        reports.append((path.parent, result.get("experiment", path.parent.parent.name), result))
    if not reports:
        parser.error("No completed runs under this folder.")
    save_report(args.output, reports)


if __name__ == "__main__":
    main()
