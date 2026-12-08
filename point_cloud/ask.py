import json, sys
sys.path.insert(0, "/tmp/rotq")
from concurrent.futures import ThreadPoolExecutor
from data import A, B
from structure_probe.providers import call

PROMPT = ("point,x,y,z\n" + A + " what's the relationship between the two set of points? Don't think, directly give me the answer point,x,y,z\n"
          + B + " and how did you find out. Directly answer")
MODELS = ["muse-spark-1.3", "muse-spark-open", "muse-wonder"]

jobs = [(m, k) for m in MODELS for k in range(2)]

def one(job):
    m, k = job
    try:
        r = call(m, PROMPT, 8000)
        return {"model": m, "rep": k, "text": r.text, "stop": r.stop, "usage": r.usage}
    except Exception as e:
        return {"model": m, "rep": k, "error": str(e)[:300]}

with ThreadPoolExecutor(16) as pool, open("/tmp/rotq/replies_muse.jsonl", "w") as f:
    for rec in pool.map(one, jobs):
        f.write(json.dumps(rec, default=str) + "\n")
print("done")
