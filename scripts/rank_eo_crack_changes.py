"""Rank the archived 649 Track 3.3 calls against v78 with independent cross-photo evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy.stats import rankdata

from eo_view_probe import load, sha, tracks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rootcause import categorize
from evaluate import iou, to_poly

RULE = "replace-joint-050-peer"


def get_scores(path, source_hash):
    doc = load(path)
    if doc["source_sha256"] != source_hash:
        raise ValueError(f"Wrong EO crop source in {path}")
    values = {(f, int(i)): p for f, obs in doc["frames"].items() for i, p in obs.items()}
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values.values()):
        raise ValueError("Invalid probability")
    return values


def site_ranks(cn, dino, groups):
    by_site = defaultdict(list)
    for n in sorted(cn):
        by_site[groups[n[0]]].append(n)
    ranks, top5 = {}, set()
    for nodes in by_site.values():
        percentile = np.array([rankdata([s[n] for n in nodes]) / len(nodes) for s in (cn, dino)])
        ranks.update({node: percentile[:, i].tolist() for i, node in enumerate(nodes)})
        order = np.argsort(-percentile.min(axis=0), kind="stable")
        top5.update(nodes[i] for i in order[:math.ceil(.05 * len(nodes))])
    return ranks, top5


def reason_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def evidence_row(node, old, new, cn, dino, aux, ranks, top5, other, old_cracks, chosen, groups):
    f, i = node
    own = math.sqrt(cn[node] * dino[node])
    pairs = sorted(other.get(node, ()))
    peers = [n for n in pairs if n in cn]
    pg = [math.sqrt(cn[n] * dino[n]) for n in peers]
    # Single-photo items use the same confidence scale as two agreeing observations.
    # They have no independent corroboration and are counted explicitly in reporting.
    weight = statistics.fmean(pg) if pg else own
    reason = new[f][i].get("reason","")
    return {"frame": f, "index": i, "site": groups[f], "cn": cn[node], "dino": dino[node],
            "cn_self": aux[0][node], "dino_self": aux[1][node], "joint": own,
            "cn_site_percentile": ranks[node][0], "dino_site_percentile": ranks[node][1],
            "peer_weight": weight, "peer_mean_joint": statistics.fmean(pg) if peers else None,
            "weighted": own * weight, "peer_count": len(peers), "peer_top5": sum(n in top5 for n in peers),
            "peer_both_above_half": sum(min(cn[n],dino[n])>=.5 for n in peers),
            "peer_incumbent": sum(n in old_cracks for n in peers),
            "peer_min_joint": min(pg,default=None), "peer_max_joint": max(pg,default=None),
            "peer_nodes": [[n[0],n[1]] for n in peers], "selected649": node in chosen,
            "old_crack": node in old_cracks, "v78_points": new[f][i]["points"],
            "was_geom_refined": old[f][i]["points"] != new[f][i]["points"],
            "reason_id": reason_id(reason) if reason else None,
            "reason_text": reason or None, "reason_proxy": categorize("crack",reason) if reason else None}


def distribution(rows):
    return {"count": len(rows), "site": dict(sorted(Counter(r["site"] for r in rows).items())),
            "independent_peer_count":dict(sorted(Counter(r["peer_count"] for r in rows).items())),
            "corroborating_peers_top5":dict(sorted(Counter(r["peer_top5"] for r in rows).items())),
            "positive_views_both_p05":dict(sorted(Counter(r["peer_both_above_half"] for r in rows).items())),
            "no_peer":sum(not r["peer_count"] for r in rows),"no_top5_peer":sum(not r["peer_top5"] for r in rows),
            "retained_649":sum(r["selected649"] for r in rows)}


def markdown_table(rows, title):
    lines = [f"## {title}","","| 排名 | 測試照片 | 面板索引 | 站 | CN 原機率 | DINO 原機率 | 本片聯合 | 他照均值 | 加權分 | 他照前5%票/他照數 | 他照兩模型≥0.5票 |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for j,r in enumerate(rows, 1):
        pm = "無配對" if not r["peer_count"] else f"{r['peer_mean_joint']:.5f}"
        lines.append(f"| {j} | {r['frame']} | {r['index']} | {r['site']} | {r['cn']:.5f} | {r['dino']:.5f} | "
                     f"{r['joint']:.5f} | {pm} | {r['weighted']:.6g} | {r['peer_top5']}/{r['peer_count']} | {r['peer_both_above_half']} |")
    return lines+[""]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base","v78","bank","scores-dir","pairs","clusters","out-json","out-md"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    source, current = load(args.base),load(args.v78)
    if set(source) != set(current):
        raise ValueError("v70 and v78 do not have the same image identities")
    eo = lambda doc: {Path(k).name:obs for k,obs in doc.items() if "/EO/" in k}
    old, new = eo(source), eo(current)
    if any([o["label"] for o in obs] != [o["label"] for o in new[f]] for f,obs in old.items()):
        raise ValueError("EO labels or panel order changed between scoring source and v78")
    source_hash = sha(args.base)
    bank=load(args.bank)
    if bank["reference_sha256"] != source_hash:
        raise ValueError("Rule bank and classifier source differ")
    initial={(f,i) for f,obs in new.items() for i,o in enumerate(obs) if o["label"]=="crack"}
    selected=set(initial)
    for f,i,points,accepted in bank["methods"][RULE]:
        if old[f][i]["points"] != points or ((f,i) in initial) == accepted:
            raise ValueError("Rule bank index/polygon changed")
        if accepted:
            selected.add((f,i))
        else:
            selected.remove((f,i))
    paths=[args.scores_dir/(n+".json") for n in ("cn","dino","cn_self","dino_self")]
    cn,dino,*aux=[get_scores(path,source_hash) for path in paths]
    if any(scores.keys()!=cn.keys() for scores in (dino,*aux)):
        raise ValueError("Model ROI sets differ")
    groups={Path(k).name:v for k,v in load(args.clusters)["assign"]["EO"].items()}
    ranks,top5=site_ranks(cn,dino,groups)
    components,_=tracks(old,load(args.pairs))
    other,independent=set(),{}
    for comp in components:
        support=top5.intersection(comp)
        if len(support)>=2:
            other.update(support)
        for n in comp:
            independent[n]=set(comp)-{n}
    if other|(initial-cn.keys()) != selected:
        raise ValueError("Unable to reproduce archived 649 physical-view selections")
    if (len(initial),len(selected),len(selected-initial),len(initial-selected)) != (73,649,616,40):
        raise ValueError("Unexpected reference or candidate pool")
    if not (initial|selected)<=set(cn):
        raise ValueError("Missing model probability on a ranked panel")
    overlaps = {n:iou(to_poly(old[n[0]][n[1]]["points"]),to_poly(new[n[0]][n[1]]["points"]))[0]
                for n in initial|selected}
    if min(overlaps.values()) < .5:
        raise ValueError("A ranked v78 panel cannot be aligned to its v70 scoring crop")
    rows={n:evidence_row(n,old,new,cn,dino,aux,ranks,top5,independent,initial,selected,groups)
          for n in sorted(initial | selected)}
    additions=sorted((rows[n] for n in selected-initial),
                     key=lambda r:(-r["weighted"],-r["joint"],r["frame"],r["index"]))
    incumbents=sorted((rows[n] for n in initial),key=lambda r:(r["weighted"],r["joint"],r["frame"],r["index"]))
    gaps=[{"k":k,"before":additions[k-1]["weighted"],"after":additions[k]["weighted"],
           "absolute":additions[k-1]["weighted"]-additions[k]["weighted"],
           "relative":1-additions[k]["weighted"]/max(additions[k-1]["weighted"],1e-300)} for k in range(1,50)]
    best=max(gaps[9:20],key=lambda g:g["absolute"])
    k=best["k"]
    reasons=Counter(r["reason_id"] for r in incumbents)
    low=Counter(r["reason_id"] for r in incumbents[:15])
    clusters_at_k={tuple(sorted([(r["frame"],r["index"])]+[(f,i) for f,i in r["peer_nodes"]]))
                   for r in additions[:k]}
    summary={"source_sha256":{path.name:sha(path) for path in (args.base,args.v78,args.bank,args.pairs,args.clusters,*paths)},
             "rule":RULE,"registered_tracks":len(components),"scored":len(cn),"added_pool_count":len(additions),
             "incumbent_count":len(incumbents),"selected_count":len(selected),"selected_incumbent":len(initial&selected),
             "v78_refined_shapes":sum(a["points"]!=b["points"] for f in old for a,b in zip(old[f],new[f])),
             "minimum_reference_iou_on_ranked_nodes":min(overlaps.values()),
             "score":"sqrt(CN*DINO) times mean sqrt(peer_CN*peer_DINO); no independent view uses own joint as fallback",
             "cut":best,"median_adjacent_gap_top50":statistics.median(g["absolute"] for g in gaps),
             "adjacent_gaps_10_to_20":gaps[9:20],"distinct_physical_groups_at_cut":len(clusters_at_k),
             "distributions":{name:distribution(rs) for name,rs in (("616_additions",additions),("top50",additions[:50]),
                                ("at_cut",additions[:k]),("incumbents73",incumbents),("low15",incumbents[:15]))},
             "v78_reason_frequency":reasons,"low15_reason_frequency":low}
    body={"summary":summary,"top50":additions[:50],"low15":incumbents[:15],
          "other_additions":additions[50:],"other_incumbents":incumbents[15:]}
    args.out_json.write_text(json.dumps(body,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
    lo=summary["distributions"]["low15"]
    m=["# Track 3.3 跨照加權裂痕排行（2026-12-03）","",
       "696 張 EO 測試照片上，v78 原有 73 處裂痕。重算雙模型案場前 5% 且有另一張照片支持的方法得到 649 處，其中保留 33 處、撤回 40 處、新增 616 處。本表從這 616 處列前 50；另把 v78 全部 73 處由低到高排序，列出後 15 處。面板索引從 0 開始。","",
       "本片聯合分為兩個監督模型原機率的幾何平均。加權分為本片聯合分乘上同一實體所有其他有效照片聯合分的算術平均，包括低分的其他視角。無其他照片時，以本片聯合分作為權重並顯示「無配對」。每個跨照元件中，同一張照片最多計一票。這是信心排序，沒有用測試真值校準。","",
       f"限定新增 10～20 處，最大相鄰絕對落差在第 {k} 處，分數 {best['before']:.6g} → {best['after']:.6g}，"
       f"差 {best['absolute']:.6g}（相對 {best['relative']:.2%}）。前 50 內所有相鄰差的中位數 {summary['median_adjacent_gap_top50']:.6g}。"
       f"這 {k} 次影像預測對應 {len(clusters_at_k)} 組已註冊的實體面板。","",
       f"既有最低 15 處中，{lo['no_peer']} 處沒有其他已註冊照片，{lo['no_top5_peer']} 處沒有另一張照片投前 5% 票。"
       f"其中 {lo['retained_649']} 處仍由 649 規則保留。低分與缺少跨照各自列出，以免將無配對當成反證。","",
       "模型原機率來自 v70 裁切位置。v78 維持各張 EO 影像的索引和標籤，35,918 個面板的幾何經過精修。機器可讀檔列出 v78 座標、原句、站內百分位、每一個他照識別碼與自訓模型原機率。",""]
    m+=markdown_table(additions[:50],"非 v78 候選前 50")
    m+=markdown_table(incumbents[:15],"v78 既有裂痕最低 15")
    args.out_md.write_text("\n".join(m),encoding="utf-8")
    print(json.dumps({key:summary[key] for key in ("cut","median_adjacent_gap_top50","distinct_physical_groups_at_cut",
          "distributions","v78_reason_frequency","low15_reason_frequency")},ensure_ascii=False))


if __name__=="__main__":
    main()
