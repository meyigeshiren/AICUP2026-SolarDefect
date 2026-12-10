"""Measure native crack ranking on annotated panel outlines with a whole site held out."""
import argparse
from collections import Counter
from pathlib import Path
import json

from diag_common import load_groups
from eo_native_routing import direct_panel_rules
from eo_view_probe import load, polygon_counts, sha, tracks


def evaluate(site, train, groups, pairs, model_dirs):
    sites = load_groups(groups)
    names = {f + ".jpg" for f, group in sites.items() if group == site}
    truth = {name:load(train / "EO/label" / (Path(name).stem + ".json"))["shapes"] for name in names}
    frames = {name:[{"label":"solar_panel","points":o["points"]} for o in rows] for name, rows in truth.items()}
    nodes = {(f,i) for f,rows in frames.items() for i in range(len(rows))}
    sources, scores, held_causes = [], [], None
    for path in model_dirs:
        run, data = load(path / "run.json"), load(path / "holdout.json")
        if (run["holdout"] != site or set(run["train_groups"]) != set(sites.values()) - {site}
                or run["group_table_sha256"] != sha(groups) or data["source_sha256"] is not None):
            raise ValueError(f"Unexpected annotation split for {path}")
        row = {(f,int(i)):v for f,obs in data["frames"].items() for i,v in obs.items()}
        if set(row) != nodes:
            raise ValueError("Held-out scores must cover exactly the annotated module indices")
        sources.append({"backbone":run["backbone"],"run":sha(path/"run.json"),"scores":sha(path/"holdout.json"),
                        "seed":run["seed"],"train_causes":run["train_cause_counts"]})
        scores.append(row)
        held_causes = run["holdout_cause_counts"]
    physical,_ = tracks(frames,load(pairs))
    selections = direct_panel_rules(frames, scores, dict.fromkeys(frames,site), physical)
    result = {name:polygon_counts(frames,truth,{node:node in selected for node in nodes},frames)
              for name,selected in selections.items()}
    return {"site":site,"geometry":"annotated outlines with all class labels hidden from selectors",
            "photos":len(frames),"modules":len(nodes),"annotation_classes":dict(Counter(
                obj["label"] for rows in truth.values() for obj in rows)),"held_causes":held_causes,
            "pairs_sha256":sha(pairs),"classifiers":sources,"methods":result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", required=True)
    for name in ("train","groups","pairs","cn","dino","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    result = evaluate(a.site,a.train,a.groups,a.pairs,(a.cn,a.dino))
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=1,allow_nan=False)
    print(result["site"],result["methods"],flush=True)


if __name__ == "__main__":
    main()
