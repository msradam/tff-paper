"""Task and question-group sizes in transfer-v4 dev.
Run from smoke/: uv run --project ext/kev --extra mlx python sims/task_groups.py ext/kev/evals/v4/transfer-v4"""
import json, sys, collections
for split in ("development",):   # never the test split before the freeze
    rows = [json.loads(l) for l in open(f"{sys.argv[1]}/{split}.jsonl")]
    by = collections.defaultdict(list)  # task (question src) -> list of (group, variant, nq)
    for r in rows:
        for q in r["questions"].values():
            by[q.get("src", "?")].append((r["_meta"]["group_id"], r["_meta"].get("variant"), r["_meta"].get("source")))
    print(f"== {split}: {len(rows)} rows, {sum(len(v) for v in by.values())} questions, {len(by)} tasks")
    for t, v in sorted(by.items()):
        g = collections.Counter(x[0] for x in v)
        sizes = collections.Counter(g.values())
        var = collections.Counter(x[1] for x in v)
        srcs = set(x[2] for x in v)
        # can 20 questions be drawn as whole groups? subset-sum over group sizes
        reach = {0}
        for s in g.values(): reach |= {a + s for a in reach if a + s <= 40}
        print(f"  {t:30s} q={len(v):3d} groups={len(g):3d} sizes={dict(sizes)} variants={dict(var)} meta_src={srcs} exact20={20 in reach}")
