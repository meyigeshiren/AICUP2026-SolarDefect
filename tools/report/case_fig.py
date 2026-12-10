"""Render report figures 3 and 4 (success / failure cases) from ir_cases.py output. Usage: python tools/report/case_fig.py <cases_dir>"""
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg, textwrap
from matplotlib import font_manager as fm
from pathlib import Path
FONT = sys.argv[2] if len(sys.argv) > 2 else "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
fm.fontManager.addfont(FONT)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
D = sys.argv[1].rstrip("/") + "/"  # ir_cases.py 的 --out 目錄
c = json.load(open(D + "cases.json"))
CN = {"H_hidden": "隱裂／電性異常", "H_bypass": "旁路二極體／電池串", "H_board": "模組板破裂", "H_cellcrack": "電池片裂紋"}
def tile(ax, site, name, title):
    f = c[site]["details"][name]
    ax.imshow(mpimg.imread(D + f"{site}_{name}"))
    ax.axis("off")
    lines = [f"{title}（{site} 留出，{name}）", f"GT 熱點 {f['gt']}；TP {f['tp']}、FN {f['fn']}、FP {f['fp']}"]
    for t in f["texts"]:
        if t["kind"] == "FN":
            lines.append(f"漏檢（GT 成因 {CN.get(t['cause'], t['cause'])}）")
            if t.get("gt_reason"):
                lines.append("GT 句：" + t["gt_reason"])
        else:
            sk = "決策分數（與基礎模型幾何平均）" if c[site]["route"] == "geometric" else "自訓機率"
            lines.append(f"{'正確' if t['kind']=='TP' else '誤報'}，{sk} {t['prob']:.2f}，規則成因：{CN.get(t['cause'])}")
            lines.append("輸出句：" + t["sentence"])
            if t.get("gt_reason"):
                lines.append(f"對應 GT 成因：{CN.get(t.get('gt_cause'), t.get('gt_cause'))}")
                lines.append("GT 句：" + t["gt_reason"])
    ax.set_title("\n".join(textwrap.fill(l, 48) for l in lines), fontsize=8.5, loc="left")
def fig(items, out, rows):
    fg, axes = plt.subplots(rows, 2 if len(items) > rows else 1, figsize=(15, 5.4 * rows))
    for ax, it in zip(axes.flat, items): tile(ax, *it)
    for ax in list(axes.flat)[len(items):]: ax.axis("off")
    fg.text(0.01, 0.003, "每格左：原始 IR 影像；右：預測與標註。黃框＝正確熱點（TP）、紅框＝誤報（FP）、藍框＝漏檢（FN）、綠細框＝已配對 GT。"
            "規則成因中的「EO 是否有裂痕」使用同幀 EO 訓練標註，不是 EO 預測。", fontsize=9)
    fg.tight_layout(rect=(0, 0.015, 1, 1)); Path(out).parent.mkdir(parents=True, exist_ok=True); fg.savefig(out, dpi=170)
fig([("G03", "train_0047.jpg", "成功 1：旁路二極體"), ("G02", "train_0005.jpg", "成功 2：隱裂"),
     ("G04", "train_0004.jpg", "成功 3：模組板破裂")], D + "../fig5_success.png", 3)
fig([("G02", "train_0025.jpg", "失敗 1：漏檢"), ("G04", "train_0145.jpg", "失敗 2：誤報"),
     ("G01", "train_0262.jpg", "失敗 3：誤報"), ("G01", "train_0137.jpg", "失敗 4：位置正確、成因錯誤")], D + "../fig6_failure.png", 2)
print("ok")
