"""Check close-range axis tick labels remain distinguishable."""
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
from pipeline import plot

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)/'curve.svg'
    plot(path, [2576,5153,10306], [1.725,1.708,1.703], 'learning', 'Rows', 'RMSE', line=True)
    texts = ET.parse(path).findall('.//{http://www.w3.org/2000/svg}text')
    labels = [node.text for node in texts if node.get('text-anchor') == 'end']
    assert len(labels) == 6 and len(set(labels)) == 6, labels
print('PASS six close-range y ticks have unique labels')
