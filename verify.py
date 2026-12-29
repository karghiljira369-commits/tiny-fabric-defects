"""Check a downloaded Colab run and its result bundle."""
from pathlib import Path
import json,zipfile,sys
import pandas as pd,numpy as np
nb=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
cells=[c for c in nb['cells'] if c['cell_type']=='code']
outputs=[o for c in cells for o in c['outputs']]
print('Cells:',[c.get('execution_count') for c in cells])
for o in outputs:
    if o['output_type']=='error':print(o['ename'],o['evalue'])
    if 'text/markdown' in o.get('data',{}): print(''.join(o['data']['text/markdown']))
assert not any(o['output_type']=='error' for o in outputs)
assert sum('image/png' in o.get('data',{}) for o in outputs)>=5
assert any('Fabric inspection' in ''.join(o.get('data',{}).get('text/markdown',[])) for o in outputs)
if len(sys.argv)>2:
    z=zipfile.ZipFile(sys.argv[2])
    assert z.testzip() is None
    assert z.read('fabric.tflite')[4:8]==b'TFL3'
    assert z.read('float.tflite')[4:8]==b'TFL3'
    d=pd.read_csv(z.open('split.csv'))
    assert len(d)==3024 and d.groupby('roll_id').split.nunique().max()==1
    t=pd.read_csv(z.open('paired.csv'))
    assert set(t['index'])==set(d[d.split=='test']['index']) and len(t)==630
    print('Keras and INT8',[(t.label==t[c]).mean() for c in ['keras','int8']])
    print(z.read('recall.csv').decode())
    print('INT8 bytes',len(z.read('fabric.tflite')))
    print('p50 and p99',np.percentile(t.ms,[50,99]))
print('Verification passed')
