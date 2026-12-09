"""Analyze saved repair reports without inference, cache generation, or training."""
import argparse
from collections import Counter
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import statistics


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def diagnose(row):
    metric = row['metrics'][0]
    details = row.get('selection_details') or []
    good = [d for d, iou in zip(details, metric['proposal_box_ious']) if iou >= .5]
    kept = [d for d in good if not d['excluded']]
    hit = metric['selected_box_iou'] is not None and metric['selected_box_iou'] >= .5
    reason = ('unscorable' if metric['selected_box_iou'] is None else 'correct_selection' if hit else
              'no_correct_inspected_proposal' if not good else
              'all_correct_proposals_excluded' if not kept else 'incorrect_crop_ranking')
    selected = next((d for d in details if d.get('selected')), None)
    ref = metric['reference_box']
    width, height = (ref[2]-ref[0], ref[3]-ref[1]) if ref else (0, 0)
    return dict(id=row['id'], task=row['task'], demo=row['demo'], frame=row['frame'], reason=reason,
        correct_dino_ranks=[d['rank'] for d in good], excluded_correct_ranks=[d['rank'] for d in good if d['excluded']],
        correct_clip_ranks=[1+sum(x.get('clip_margin', -float('inf')) > d.get('clip_margin', -float('inf'))
                                 for x in details if not x['excluded']) for d in kept],
        selected_dino_rank=selected['rank'] if selected else None,
        reference_width=width, reference_height=height, reference_pixels=metric['reference_pixels'],
        small_reference=min(width, height) < 16,
        rectangular_center_crop_retained_fraction=min(width, height)/max(width, height) if width and height else None,
        occlusion_status='Not measured: visible masks alone do not establish full-object occlusion.',
        selected_box_iou=metric['selected_box_iou'], selected_mask_iou=metric['selected_mask_iou'])


def metrics(rows):
    result = {}
    for method in sorted({r['method'] for r in rows}):
        selected = [r for r in rows if r['method'] == method]
        groups = {'all': selected}
        groups.update({t:[r for r in selected if r['task']==t] for t in sorted({r['task'] for r in selected})})
        result[method] = {}
        for group, members in groups.items():
            channels = {}
            for channel, name in enumerate(('target','basket')):
                ms = [r['metrics'][channel] for r in members if r['metrics'][channel]['selected_box_iou'] is not None]
                channels[name] = dict(frames=len(members), scorable=len(ms),
                    box_hits=sum(m['selected_box_iou'] >= .5 for m in ms),
                    box_hit_rate=mean([m['selected_box_iou'] >= .5 for m in ms]),
                    proposal_hits=sum((m['best_proposal_box_iou'] or 0) >= .5 for m in ms),
                    proposal_recall=mean([(m['best_proposal_box_iou'] or 0) >= .5 for m in ms]),
                    mean_mask_iou=mean([m['selected_mask_iou'] for m in ms]))
            result[method][group] = channels
    return result


def analyze(report):
    if not report['completed']:
        raise ValueError('Analyze a completed report; preserve partial reports separately')
    rows = [r for r in report['rows'] if r['method']=='clip_candidate']
    failures = [diagnose(r) for r in rows]
    # These use the OLD saved similarities, not the new square-crop representation.
    ablations = {}
    for name, scoring in [('old_absolute_similarity', lambda d:d['clip_target_similarity']),
                          ('old_margin_plus_confidence', lambda d:d['clip_margin']+.05*d['dino_score'])]:
        hits = 0
        for row in rows:
            candidates = [d for d in row['selection_details'] if not d['excluded']]
            chosen = max(candidates,key=scoring) if candidates else None
            hits += bool(chosen and row['metrics'][0]['proposal_box_ious'][chosen['rank']-1]>=.5)
        ablations[name] = dict(box_hits=hits, frames=len(rows), mask_iou=None,
                              note='Retrospective development-only box ranking; SAM was not rerun.')
    tasks = {}
    for task in sorted({r['task'] for r in rows}):
        members = [r for r in failures if r['task']==task]
        tasks[task] = dict(causes=dict(Counter(r['reason'] for r in members)),
            correct_dino_rank_histogram=dict(Counter(str(rank) for r in members for rank in r['correct_dino_ranks'])),
            correct_clip_rank_histogram=dict(Counter(str(rank) for r in members for rank in r['correct_clip_ranks'])))
    return dict(original_stage=report['stage'], current_use='Previously inspected training-demo development evidence',
        metrics=metrics(report['rows']), causes=dict(Counter(r['reason'] for r in failures)),
        correct_proposals_excluded=sum(len(r['excluded_correct_ranks']) for r in failures),
        tasks=tasks, frames=failures, retrospective_box_ablations=ablations,
        limitations=['Proposal recall refers only to the inspected top-k pool, not every raw DINO query.',
                    'Small size and center-crop loss are risk factors; these reports do not prove causality.',
                    'Grounding failures do not establish the sole cause of control failure.'])


class ReviewImages(HTMLParser):
    def __init__(self):
        super().__init__(); self.tag=None; self.sample=''; self.label=''; self.images={}
    def handle_starttag(self, tag, attrs):
        self.tag=tag
        if tag=='img':
            source=dict(attrs).get('src','')
            if source.startswith('data:image/png;base64,'):
                self.images[(self.sample,self.label)]=source
    def handle_endtag(self, tag):
        self.tag=None
    def handle_data(self, data):
        if self.tag=='h2': self.sample=data
        if self.tag=='h3': self.label=data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development',required=True);p.add_argument('--validation',required=True)
    p.add_argument('--development-html');p.add_argument('--validation-html')
    p.add_argument('--output-dir',required=True)
    a=p.parse_args(); out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    combined={}; parts=['<!doctype html><meta charset="utf-8"><title>Grounding failure analysis</title>',
        '<style>body{font:16px system-ui;max-width:1200px;margin:24px auto}pre{white-space:pre-wrap}img{width:360px}</style>',
        '<h1>Grounding failure analysis</h1><p>Historical results; both inspected sets are now development evidence. No new model accuracy is claimed.</p>']
    for stage,path,visual in [('development',a.development,a.development_html),('validation',a.validation,a.validation_html)]:
        report=json.loads(Path(path).read_text()); analysis=analyze(report)
        analysis['source_sha256']=hashlib.sha256(Path(path).read_bytes()).hexdigest();combined[stage]=analysis
        compact={k:v for k,v in analysis.items() if k!='frames'}
        parts+=['<h2>'+stage+'</h2><pre>'+html.escape(json.dumps(compact,indent=2))+'</pre>']
        if visual:
            parser=ReviewImages();parser.feed(Path(visual).read_text())
            analysis['html_sha256']=hashlib.sha256(Path(visual).read_bytes()).hexdigest()
            # One representative per task and observed failure class; every frame remains in JSON.
            seen=set()
            for frame in analysis['frames']:
                key=(frame['task'],frame['reason'])
                if key in seen:continue
                seen.add(key);parts+=['<h3>'+html.escape(frame['id']+' — '+frame['reason'])+'</h3>']
                for label in ('Simulator reference','clip_candidate','oracle_box_sam'):
                    source=parser.images.get((frame['id'],label))
                    if source:parts+=['<figure style="display:inline-block;margin:4px"><figcaption>'+label+'</figcaption><img src="'+source+'"></figure>']
    payload=json.dumps(combined,indent=2)+'\n'
    if (out/'analysis.json').exists() and (out/'analysis.json').read_text()!=payload:
        raise ValueError('Analysis differs from existing output; choose a new directory')
    (out/'analysis.json').write_text(payload);(out/'analysis.html').write_text('\n'.join(parts))
    print(json.dumps({k:dict(causes=v['causes'],ablations=v['retrospective_box_ablations']) for k,v in combined.items()},indent=2))
    print('Saved:',out/'analysis.html')


if __name__=='__main__':main()
