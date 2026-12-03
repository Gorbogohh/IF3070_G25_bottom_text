"""Real sequential Python notebook executor; no Jupyter dependency."""
import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

def execute(path):
    path=Path(path).resolve(); nb=json.loads(path.read_text()); namespace={'__name__':'__main__'}
    old=Path.cwd(); os.chdir(path.parent)
    try:
        for count,cell in enumerate([c for c in nb['cells'] if c['cell_type']=='code'],1):
            stream=io.StringIO(); displays=[]
            def display_svg(p):
                displays.append({'output_type':'display_data','data':{'image/svg+xml':Path(p).read_text(),'text/plain':'SVG figure '+str(p)},'metadata':{}})
            namespace['display_svg']=display_svg
            with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                exec(compile(''.join(cell['source']),str(path), 'exec'),namespace)
            cell['execution_count']=count
            cell['outputs']=[{'output_type':'stream','name':'stdout','text':stream.getvalue()}]+displays
        path.write_text(json.dumps(nb,indent=1))
    finally: os.chdir(old)
    print('Executed',path,'code cells',count)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('notebook'); a=p.parse_args(); execute(a.notebook)
