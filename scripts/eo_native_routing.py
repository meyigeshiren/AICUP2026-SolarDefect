"""Compare and deploy the five EO corroboration rules frozen in commit e5c44cc."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from eo_view_probe import crack_evidence, load, polygon_counts, sha, tracks

RULES = ("physical", "both-absolute", "cn-rank", "both-rank", "rank-or-physical")


def direct_panel_rules(frames, scores, rank_groups, physical):
    """Rank all module crops inside each site, independently of crack-detector proposals."""
    cn, dino = scores
    if cn.keys() != dino.keys():
        raise ValueError("Native classifiers scored different panels")
    groups = defaultdict(list)
    for node in sorted(cn):
        groups[rank_groups[node[0]]].append(node)
    runs = {name:set() for name in ("joint-005", "joint-015", "joint-030", "joint-050", "joint-050-peer")}
    runs["native-absolute"] = {n for n in cn if min(cn[n],dino[n]) >= .5}
    for ids in groups.values():
        ranks = [rankdata([m[i] for i in ids]) for m in (cn,dino)]
        # Both classifiers must rank a module highly. A stable order resolves exact rank ties.
        joint = np.minimum(*ranks)
        order = np.argsort(-joint,kind="stable")
        for percent, name in ((.005,"joint-005"),(.015,"joint-015"),(.03,"joint-030"),(.05,"joint-050")):
            n = int(np.ceil(percent * len(ids)))
            runs[name].update(ids[i] for i in order[:n])
    selected = runs["joint-050"]
    for track in physical:
        support = selected.intersection(track)
        if len(support) >= 2:
            runs["joint-050-peer"].update(support)
    return runs


def routing(frames, proposals, physical, scores, rank_groups):
    connected = set()
    for component in physical:
        found = proposals.intersection(component)
        if len(found) >= 2:
            connected.update(found)
    cn, dino = scores
    if set(cn) != set(dino):
        raise ValueError("The two model outputs cover different ROIs")
    ranked = []
    for model in scores:
        clusters = defaultdict(list)
        for node, p in model.items():
            clusters[rank_groups[node[0]]].append(p)
        cut = {k: np.quantile(v, .95) for k, v in clusters.items()}
        ranked.append({node for node, p in model.items() if p >= cut[rank_groups[node[0]]]})
    both_rank = ranked[0] & ranked[1]
    extra = (connected, {n for n in cn if cn[n] >= .50 and dino[n] >= .50},
             ranked[0], both_rank, both_rank | connected)
    incumbent = {(f,i) for f,obs in frames.items() for i,o in enumerate(obs) if o["label"] == "crack"}
    return {rule: (support & proposals) - incumbent for rule, support in zip(RULES, extra, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["evaluate","test"])
    for name in ("base","proposals","pairs","cn","dino","out","train","clusters","selected","candidate","matrix"):
        parser.add_argument("--"+name, type=Path, required=name in ("base","proposals","pairs","cn","dino","out"))
    parser.add_argument("--probe-rule", choices=(*RULES, "detector-only"), help="Export any rule directly")
    parser.add_argument("--proposal-floor", type=float, default=.70,
                        help="Minimum confidence of an independently detected crack")
    parser.add_argument("--direct-panels", action="store_true", help="Also classify every scored module")
    parser.add_argument("--method-bank", type=Path, help="Record the scored panel indices for every rule")
    args = parser.parse_args()
    if not 0 <= args.proposal_floor <= 1:
        parser.error("Proposal confidence must be between 0 and 1")
    if args.out.exists() or args.candidate and args.candidate.exists():
        raise FileExistsError(args.out)
    if args.action == "test" and not args.clusters or args.action == "evaluate" and not args.train:
        parser.error("Test needs cluster assignments; G01 evaluation needs original training annotation path")
    if args.candidate and not (args.action == "test" and args.matrix and (args.selected or args.probe_rule)):
        parser.error("Writing predictions requires a chosen rule or selection file, matrix and test mode")
    base = load(args.base)
    frames = {Path(k).name:v for k,v in base.items() if "/EO/" in k}
    datasets = [load(path) for path in (args.cn,args.dino)]
    input_hash = sha(args.base)
    if any(d["source_sha256"] != input_hash or set(d["frames"]) != set(frames) for d in datasets):
        raise ValueError("Archived predictions and score identities differ")
    scores = [{(f,int(i)):p for f,obs in d["frames"].items() for i,p in obs.items()} for d in datasets]
    proposals = set(crack_evidence(frames,args.proposals,args.proposal_floor))
    phys, _ = tracks(frames,load(args.pairs))
    rank_groups = dict.fromkeys(frames, "held_out")
    if args.action == "test":
        rank_groups = {Path(k).name:g for k,g in load(args.clusters)["assign"]["EO"].items()}
        if set(rank_groups) != set(frames):
            raise ValueError("Ambiguous or absent EO virtual site assignments")
    added = routing(frames,proposals,phys,scores,rank_groups)
    added["detector-only"] = {(f, i) for f, i in proposals if frames[f][i]["label"] != "crack"}
    incumbent = {(f,i) for f,items in frames.items() for i,o in enumerate(items) if o["label"] == "crack"}
    replacements = {}
    if args.direct_panels:
        direct = direct_panel_rules(frames,scores,rank_groups,phys)
        added.update({name:nodes-incumbent for name,nodes in direct.items()})
        # Keep prior labels for the small number of modules without classifier scores.
        unscored = incumbent - set(scores[0])
        replacements = {"replace-"+name:nodes|unscored for name,nodes in direct.items()}
    if args.method_bank:
        changes = {rule: [[f, int(i), frames[f][i]["points"]] for f, i in sorted(nodes)]
                   for rule, nodes in added.items()}
        for rule, nodes in replacements.items():
            changes[rule] = [[f,int(i),frames[f][i]["points"],(f,i) in nodes]
                             for f,i in sorted(nodes ^ incumbent)]
        with args.method_bank.open("x", encoding="utf8") as stream:
            json.dump({"reference_sha256": input_hash, "methods": changes}, stream, allow_nan=False)
    result = {"frozen_git":"e5c44cc6f6e7e797e7717607f4fbc6dec37e80c8","input_sha256":{
              k:sha(v) for k,v in vars(args).items() if isinstance(v,Path) and v.is_file() and k not in ("out","candidate")
              and k != "train"},"proposal_floor":args.proposal_floor,"scored":len(scores[0]),"scorable_proposals":len(proposals),
              "promotions":{r:len(v) for r,v in added.items()},
              "promotions_by_site":{r:dict(Counter(rank_groups[f] for f,i in v)) for r,v in added.items()}}
    if replacements:
        result["replacements"] = {r:{"added":len(v-incumbent),"removed":len(incumbent-v),"predicted":len(v)}
                                  for r,v in replacements.items()}
    if args.action == "evaluate":
        if any(not f.startswith("train_") for f in frames):
            raise ValueError("Evaluation requires training frames")
        gt = {f:load(args.train/"EO/label"/(Path(f).stem+".json"))["shapes"] for f in frames}
        totals = {}
        for rule, extra in added.items():
            calls = {(f,i):o["label"] == "crack" or (f,i) in extra for f,obs in frames.items() for i,o in enumerate(obs)}
            totals[rule] = polygon_counts(frames,gt,calls,frames)
        for rule, selected in replacements.items():
            calls = {(f,i):(f,i) in selected for f,obs in frames.items() for i in range(len(obs))}
            totals[rule] = polygon_counts(frames,gt,calls,frames)
        result["metrics"] = totals
        if args.direct_panels:
            base_calls = {(f,i):o["label"] == "crack" for f,obs in frames.items() for i,o in enumerate(obs)}
            result["incumbent"] = polygon_counts(frames,gt,base_calls,frames)
            result["all_scored_modules"] = polygon_counts(frames,gt,dict.fromkeys(base_calls,False) |
                                                        dict.fromkeys(scores[0],True),frames)
        result["winner"] = max(RULES,key=lambda r:(totals[r]["tiou"],-totals[r]["fp"]))
    elif args.candidate:
        chosen = load(args.selected) if args.selected else {}
        if args.selected and (chosen["frozen_git"] != result["frozen_git"] or "metrics" not in chosen):
            raise ValueError("Expected held-out rule selection artifact")
        rule = args.probe_rule or chosen["winner"]
        matrix = load(args.matrix)["matrix"]
        sentence = max(sorted(matrix),key=lambda s:min(matrix[s][c] for c in ("C_struct","C_surface","C_impact")))
        for f,i in added[rule]:
            frames[f][i].update(label="crack",reason=sentence)
        if added[rule]:
            with args.candidate.open("x",encoding="utf-8") as stream:
                json.dump(base,stream,ensure_ascii=False,allow_nan=False)
        else:
            # Preserve canonical byte identity for unchanged predictions, regardless of source formatting.
            with args.candidate.open("xb") as stream:
                stream.write(args.base.read_bytes())
        result.update(rule=rule,selection="exploratory" if args.probe_rule else "heldout_winner",
                      heldout_winner=chosen.get("winner"),candidate=str(args.candidate),candidate_sha256=sha(args.candidate))
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
