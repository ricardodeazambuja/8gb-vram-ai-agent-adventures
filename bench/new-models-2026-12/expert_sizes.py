import glob,re
from gguf import GGUFReader
r=GGUFReader(glob.glob('models/nemotron-lightning-30b-a3b/NVIDIA*.gguf')[0])
print({k:r.fields[k].contents() for k in r.fields if re.search(r'block_count|expert_(used_)?count',k)})
e={}
for t in r.tensors:
  if '_exps' in t.name: b=int(t.name.split('.')[1]); e[b]=e.get(b,0)+t.n_bytes
print(len(e),{round(v/2**20) for v in e.values()},list(e))
