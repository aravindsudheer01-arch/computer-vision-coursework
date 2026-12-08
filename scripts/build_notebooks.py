"""Build and execute self-contained notebooks from readable percent-format sources.

Uses only the project's scientific dependencies, not a running Jupyter server.
Never reads or writes the original coursework notebooks.
"""
import base64
import contextlib
import html
import io
import json
import os
import platform
from pathlib import Path
import re
import time

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/aravind-notebook-review-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def cells_from_source(path):
    cells = []
    for part in re.split(r'^# %%', path.read_text(), flags=re.M)[1:]:
        header, _, body = part.partition('\n')
        markdown = '[markdown]' in header
        if markdown:
            body = '\n'.join(line[2:] if line.startswith('# ') else '' if line == '#' else line
                             for line in body.splitlines()).strip() + '\n'
        cell = {'cell_type': 'markdown' if markdown else 'code',
                'id': f'cell-{len(cells):02}', 'metadata': {},
                'source': body.strip() + '\n'}
        if not markdown:
            cell.update(execution_count=None, outputs=[])
            if 'core' in header:
                cell['metadata']['tags'] = ['core']
        cells.append(cell)
    return cells


def markdown_html(source):
    """Small renderer for these notebooks; code/output use escaped pre blocks."""
    def inline(text):
        text = html.escape(text)
        text = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', r'<a href="\2">\1</a>', text)
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
        return re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    rendered = []
    for paragraph in source.strip().split('\n\n'):
        match = re.match(r'^(#{1,3}) (.*)', paragraph)
        if match:
            level = len(match[1])
            rendered.append(f'<h{level}>{inline(match[2])}</h{level}>')
        else:
            rendered.append('<p>' + inline(paragraph).replace('\n', ' ') + '</p>')
    return '\n'.join(rendered)


def build(name):
    cells = cells_from_source(ROOT / 'notebook_sources' / f'{name}.py')
    namespace = {'__name__': '__main__'}
    html_parts = []
    code_count = 0
    started = time.monotonic()
    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'markdown':
            html_parts.append(markdown_html(cell['source']))
            continue
        code_count += 1
        cell['execution_count'] = code_count
        stream = io.StringIO()
        def capture(*args, **kwargs):
            for number in plt.get_fignums():
                png = io.BytesIO()
                plt.figure(number).savefig(png, format='png', bbox_inches='tight')
                cell['outputs'].append({'output_type': 'display_data', 'metadata': {},
                                        'data': {'image/png': base64.b64encode(png.getvalue()).decode(),
                                                 'text/plain': ['<Matplotlib figure>']}})
            plt.close('all')
        plt.show = capture
        print(f'{name}: code cell {code_count}', flush=True)
        with contextlib.redirect_stdout(stream):
            exec(compile(cell['source'], f'{name}:cell-{index}', 'exec'), namespace)
        capture()
        if stream.getvalue():
            cell['outputs'].insert(0, {'output_type': 'stream', 'name': 'stdout', 'text': stream.getvalue()})
        html_parts.append('<details><summary>Code</summary><pre>' + html.escape(cell['source']) + '</pre></details>')
        for output in cell['outputs']:
            if output['output_type'] == 'stream':
                html_parts.append('<pre class="output">' + html.escape(output['text']) + '</pre>')
            else:
                html_parts.append('<img alt="Computed notebook figure" src="data:image/png;base64,' + output['data']['image/png'] + '">')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                           'language_info': {'name': 'python', 'version': platform.python_version()}},
                'nbformat': 4, 'nbformat_minor': 5}
    (ROOT / f'{name}.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    style = '''body{max-width:1040px;margin:45px auto;padding:0 24px;font:17px/1.65 system-ui;color:#1d2933;background:#fafafa}
    h1{font-size:36px;line-height:1.2}h2{border-top:1px solid #ccc;padding-top:24px;margin-top:40px}
    img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.5 monospace;padding:18px;background:#eee;border-radius:6px}
    a{color:#17655c}details{margin:20px 0}summary{cursor:pointer;font-weight:600}p{margin:18px 0}code{font-size:.9em}'''
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>' + name.replace('_', ' ').title() + '</title><style>' + style + '</style><body>' + '\n'.join(html_parts) + '</body></html>'
    (ROOT / f'{name}.html').write_text(page)
    return {'notebook': name, 'executed_code_cells': code_count, 'seconds': round(time.monotonic() - started, 2), 'status': 'passed'}


if __name__ == '__main__':
    os.chdir(ROOT)
    results = [build(name) for name in ['image_stitching', 'kmeans_clustering']]
    (ROOT / 'execution_results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
