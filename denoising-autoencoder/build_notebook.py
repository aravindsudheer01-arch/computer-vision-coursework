"""Build an executed, readable notebook and an offline HTML preview.

Executes trusted project cells in order in one fresh namespace. No server is
needed. The notebook embeds the model/evaluation code from autoencoder.py;
only figure formatting is imported from run_experiment.py.
"""
import ast
import base64
import contextlib
import html
import io
import json
import os
from pathlib import Path
import platform
import re
import textwrap
import time

import nbformat

ROOT=Path(__file__).resolve().parent


def definition(source, name):
    node=next(n for n in ast.parse(source).body if getattr(n,'name',None)==name)
    start=min([node.lineno]+[d.lineno for d in node.decorator_list])
    return '\n'.join(source.splitlines()[start-1:node.end_lineno])


def build():
    os.chdir(ROOT)
    core=(ROOT/'autoencoder.py').read_text()
    experiment=(ROOT/'run_experiment.py').read_text()
    nb=nbformat.v4.new_notebook()
    cells=nb.cells
    def md(s): cells.append(nbformat.v4.new_markdown_cell(s))
    def code(s): cells.append(nbformat.v4.new_code_cell(s))
    def functions(*names): code('\n\n'.join(definition(core,name) for name in names))
    md('''# Denoising autoencoder
**Aravind Sudheer · Monash University ECE4179 coursework (2025) · Portfolio revision, December 2026**

Can a small fully connected network learn to reconstruct clean grayscale faces
from synthetically corrupted inputs? This notebook preserves the original
1,024 → 128 → 1,024 architecture and focuses on a trustworthy evaluation.

The course supplied the task, dataset, architecture guidance and code scaffold.
My submission implemented the dataset, model, training and PSNR evaluation.
This portfolio revision adds reproducible splits/noise, validation-only model
selection, checkpoint reload checks and a fixed Gaussian baseline. See
`CONTRIBUTIONS.md` for the detailed breakdown and AI-assistance acknowledgement.

Run from the project folder. Set `FACE_DATA_PATH` or provide `data/face_data.npy`.
All outputs go into this portfolio folder; no original coursework is edited.''')
    code('''from copy import deepcopy
import hashlib, random, json, csv, os, platform, importlib.metadata
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from IPython.display import Image, display
from run_experiment import CONFIG, make_figures

data_path = Path(os.environ.get('FACE_DATA_PATH', 'data/face_data.npy'))
output = Path('results')
if not data_path.is_file():
    raise FileNotFoundError('Provide an authorised face_data.npy in data/ or set FACE_DATA_PATH.')
print('CPU experiment; no API key required.')
print(json.dumps(CONFIG, indent=2))''')
    md('''## 1. Split first, then corrupt
The 1,800 supplied 64×64 images are resized to 32×32 using the coursework
preprocessing. A seeded image-level split allocates 1,260 / 270 / 270 examples.
Exact duplicates after resizing are rejected. This does not establish that
different subsets contain different people: identity metadata is unavailable.

Training gets fresh Gaussian noise (σ=0.15). Validation and test each use their
own fixed noise seed. Clipping keeps all inputs in [0,1]. Fixed evaluation noise
makes comparisons repeatable without suppressing useful training augmentation.''')
    functions('seed_everything','load_faces','make_splits','corrupt','NoisyFaces')
    md('''## 2. The original network
The encoder flattens a 32×32 image, maps 1,024 pixels to 128 features, then applies
batch normalisation and LeakyReLU. The decoder maps 128 features to 1,024 pixels;
sigmoid bounds the reconstruction. This is a dense autoencoder, not a CNN.
Batch-normalisation statistics update during training but remain fixed in evaluation.''')
    functions('DenoisingAutoencoder')
    md('''## 3. Train on training data, choose on validation
The training function cannot accept test data. It keeps a copy of the best
validation checkpoint and restores it after 30 epochs. The original summed-MSE
optimisation is retained; reported MSE is divided by the number of pixels.
Training loss is measured online as weights change, while validation loss uses
the end-of-epoch model. Their difference is not a strict generalisation-gap estimate.''')
    functions('evaluate_mse','fit')
    md('''## 4. Define the comparison before inspecting the test results
The baseline is a fixed 3×3 blur with weights proportional to the outer product
of [1,2,1]. Its parameters are not tuned. All three methods will be scored on
the same noisy inputs and clean targets.

PSNR is calculated per image as −10 log10(MSE), then averaged across images.
Higher is better. Identical images correctly give infinite PSNR. This is not
the same as taking the logarithm of the dataset-wide average MSE.''')
    functions('psnr_per_image','gaussian_baseline','predict','score','load_checkpoint')
    # Embed the exact experiment steps rather than maintain a second training implementation.
    body=definition(experiment,'run').split('\n',1)[1]
    body=textwrap.dedent(body)
    body=body.rsplit('    return report',1)[0] if '    return report' in body else body
    body=body.removesuffix('return report')
    markers=['checkpoint =', '# Test data never', 'metrics =', 'make_figures(']
    chunks=[]
    for marker in markers:
        before,body=body.split(marker,1)
        chunks.append(before.rstrip())
        body=marker+body
    chunks.append(body.rstrip())
    headings=[
        '## 5. Run the seeded training experiment\nNo test examples enter training or checkpoint selection.',
        '## 6. Save and reload the selected model\nThe checkpoint includes configuration, split indices and the dataset checksum.',
        '## 7. Evaluate the reserved test split\nGenerate its fixed noisy inputs only after training. Predictions are reused for metrics and figures.',
        '## 8. Save the evidence\nRecord per-image metrics, split indices, dependencies and limitations alongside aggregate results.',
        '## 9. Inspect the results\nPublic figures show training and test metrics. Face-image comparisons are generated locally and excluded from publication.']
    for heading,chunk in zip(headings,chunks):
        md(heading); code(chunk)
    code("for filename in ['learning_curve.png', 'test_psnr.png']:\n    display(Image(filename=str(output/'figures'/filename)))")
    md('''## What this demonstrates — and what it does not
This is an educational implementation of a prescribed shallow autoencoder.
It demonstrates noisy-clean training pairs, a bottleneck representation,
backpropagation, batch normalisation, checkpoint selection and reproducible evaluation.

The revised experiment tests one training seed and one synthetic noise level.
The old coursework also used this dataset, so the new reserved split is not an
external benchmark. Face identities may overlap between splits; unseen-person
generalisation is not established. Some fine detail is smoothed away. The
Gaussian comparison is a simple reference, not a claim against modern denoisers.

The source data and derived-face images are excluded from this public package.
The training script can generate a local comparison from an authorised data copy.
No old coursework scores are presented as results of this revised experiment.''')

    started=time.monotonic()
    namespace={'__name__':'__main__'}
    active_outputs=[]
    def capture_display(obj):
        payload=obj._repr_png_()
        if isinstance(payload, tuple): payload=payload[0]
        encoded=payload if isinstance(payload,str) else base64.b64encode(payload).decode()
        active_outputs.append(nbformat.v4.new_output('display_data',data={
            'image/png':encoded,
            'text/plain':'<Computed experiment figure>'}))
    import IPython.display
    original_display=IPython.display.display
    IPython.display.display=capture_display
    count=0
    try:
        for cell in cells:
            if cell.cell_type!='code': continue
            count+=1; cell.execution_count=count
            active_outputs=cell.outputs
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                exec(compile(cell.source,f'denoising_autoencoder:cell{count}','exec'),namespace)
            if stream.getvalue():
                cell.outputs.insert(0,nbformat.v4.new_output('stream',name='stdout',text=stream.getvalue()))
            print(f'Executed code cell {count}',flush=True)
    finally:
        IPython.display.display=original_display
    nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                 'language_info':{'name':'python','version':platform.python_version()}}
    nbformat.validate(nb)
    nbformat.write(nb,ROOT/'denoising_autoencoder.ipynb')
    # Escape code/output and embed all figures; the preview works offline.
    parts=[]
    for cell in cells:
        if cell.cell_type=='markdown':
            for paragraph in cell.source.split('\n\n'):
                content=html.escape(paragraph)
                content=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',content)
                content=re.sub(r'`([^`]+)`',r'<code>\1</code>',content)
                match=re.match(r'^(#{1,2}) (.*)',content)
                if match:
                    level=len(match[1]); parts.append(f'<h{level}>{match[2]}</h{level}>')
                    remainder=content[match.end():].strip()
                    if remainder:parts.append('<p>'+remainder+'</p>')
                else:parts.append('<p>'+content+'</p>')
        else:
            parts.append('<details><summary>Show code</summary><pre>'+html.escape(cell.source)+'</pre></details>')
            for o in cell.outputs:
                if o.output_type=='stream':parts.append('<pre>'+html.escape(o.text)+'</pre>')
                elif 'image/png' in o.get('data',{}):parts.append('<img alt="Computed denoising experiment figure" src="data:image/png;base64,'+o.data['image/png']+'">')
    style='''body{font:17px/1.65 system-ui;max-width:1000px;margin:40px auto;padding:0 24px;background:#fafaf7;color:#213531}h1{font-size:40px;line-height:1.2}h2{border-top:1px solid #cfd9d4;padding-top:24px;margin-top:40px}pre{font:13px/1.5 monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#edf0eb;padding:18px;border-radius:8px}img{max-width:100%;height:auto}summary{cursor:pointer;color:#176b64;font-weight:600}details{margin:20px 0}'''
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Denoising autoencoder — Aravind Sudheer</title><style>'+style+'</style><body>'+''.join(parts)+'</body></html>'
    (ROOT/'denoising_autoencoder.html').write_text(page)
    (ROOT/'execution_results.json').write_text(json.dumps({'status':'passed','executed_code_cells':count,
        'seconds':round(time.monotonic()-started,2),'method':'Sequential Python execution in a fresh namespace; nbformat validation'},indent=2)+'\n')


if __name__=='__main__': build()
