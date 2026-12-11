import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
import os
FONT = sys.argv[2] if len(sys.argv) > 2 else "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
fm.fontManager.addfont(FONT)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
OUT = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else "figures/"
os.makedirs(OUT, exist_ok=True)

def box(ax, x, y, w, h, text, fc="#ffffff", ec="#333333", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            fontweight="bold" if bold else "normal", linespacing=1.35)
    return (x, y, w, h)

def arrow(ax, p, q, label="", fs=7.5, off=(0, 0), color="#333333", style="-|>", ls="-"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=1.1, linestyle=ls))
    if label:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, fontsize=fs, ha="center",
                va="center", color="#1f4e79", bbox=dict(fc="white", ec="none", pad=0.6))

def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b): return (b[0], b[1] + b[3] / 2)
def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b): return (b[0] + b[2] / 2, b[1])

# ---------------- Figure 1: inference ----------------
fig, ax = plt.subplots(figsize=(16, 9.2))
ax.set_xlim(0, 32); ax.set_ylim(0, 16.2); ax.axis("off")
IRC, EOC, XC = "#fdebd3", "#dbe9f6", "#e8f3e0"
ax.text(0.2, 15.9, "IR 分支（熱影像，640×512）", fontsize=11, fontweight="bold", color="#9c4a00")
ax.text(0.2, 8.0, "EO 分支（可見光，1920×1080）", fontsize=11, fontweight="bold", color="#1f4e79")

ir_in = box(ax, 0.2, 13.2, 2.6, 2.0, "輸入\nIR 影像", IRC, bold=True)
ir_pre = box(ax, 3.8, 13.0, 3.6, 2.4, "前處理\n轉灰階；畫面平均 HSV\n飽和度 > 40 判為偽彩色", IRC)
ir_det = box(ax, 8.4, 13.0, 3.8, 2.4, "模組偵測\nYOLO11l-seg（960）\n全資料訓練", IRC)
ir_exp = box(ax, 13.2, 13.0, 3.2, 2.4, "後處理\n多邊形外擴 0.5 px", IRC)
ir_cls = box(ax, 17.4, 13.0, 4.4, 2.4, "熱點分類\nConvNeXt-Tiny×3＋Small×2\n（偽標籤自訓第 3 輪＋MMD）\n原圖＋水平翻轉取平均", IRC)
ir_cnt = box(ax, 22.8, 13.0, 4.4, 2.4, "數量校準\n偽彩色：依排名取固定數量\n灰階：3 seed 一致性規則\n＋本站 Otsu 切點", IRC)
ir_rea = box(ax, 28.2, 13.0, 3.6, 2.4, "根因判斷\n熱面積、列／欄不均、\nEO 是否有裂痕\n→ 成因 → 代表句", IRC)
mv = box(ax, 17.4, 9.4, 9.8, 2.2, "多視角一致（跨模態）\nEO 縮圖相似度找候選 → SIFT＋RANSAC 驗證（≥100 內點）\n→ IR 配準（≥25 內點）→ 同一實體模組多數決", XC)

eo_in = box(ax, 0.2, 3.6, 2.6, 2.0, "輸入\nEO 影像", EOC, bold=True)
eo_pre = box(ax, 3.8, 3.4, 3.6, 2.4, "前處理\n官方 baseline 前處理；\nYOLO 以 1280 輸入", EOC)
eo_prb = box(ax, 8.1, 5.0, 4.4, 2.0, "官方 PRB-FPN\n面板＋裂痕（裂痕 ≥0.70）", EOC)
eo_new = box(ax, 8.1, 1.4, 4.4, 3.0, "新增裂痕偵測\nYOLO11m-seg ×3\nzoom-out ≥0.5／移植 ≥0.85\n／測試背景 copy-paste ≥0.85", EOC)
eo_uni = box(ax, 13.2, 3.4, 3.2, 2.4, "聯集\n只加入不與既有\n裂痕重疊者", EOC)
eo_geo = box(ax, 17.4, 3.4, 4.4, 2.4, "幾何精修\n斜四邊形角點（IoU≥0.70）\n遮罩 TTA（原圖＋翻轉）\n雙解析度角點取中點", EOC)
eo_rea = box(ax, 22.8, 3.4, 4.4, 2.4, "裂痕根因\n官方偵測：Qwen2.5-0.5B\n（偵測框轉文字描述 → snap）\n新增裂痕：maximin 參考句", EOC)
out = box(ax, 28.2, 6.6, 3.6, 3.0, "合併 IR＋EO\n→ 官方格式檢查\n→ 提交 JSON", "#f2f2f2", bold=True)

arrow(ax, right(ir_in), left(ir_pre), "影像")
arrow(ax, right(ir_pre), left(ir_det), "灰階影像")
arrow(ax, right(ir_det), left(ir_exp), "多邊形")
arrow(ax, right(ir_exp), left(ir_cls), "模組裁切")
arrow(ax, right(ir_cls), left(ir_cnt), "熱點機率")
arrow(ax, right(ir_cnt), left(ir_rea), "熱點標籤")
arrow(ax, (22.3, 11.6), (22.3, 13.0), "一致標籤", off=(1.1, 0))
arrow(ax, (19.6, 13.0), (19.6, 11.6), "各視角判定", off=(-1.2, 0))
arrow(ax, right(eo_in), left(eo_pre), "影像")
arrow(ax, (7.4, 5.2), left(eo_prb), "影像", off=(0, 0.3))
arrow(ax, (7.4, 4.0), left(eo_new), "影像", off=(0, -0.3))
arrow(ax, right(eo_prb), (13.2, 5.2), "框＋分數", off=(0, 0.35))
arrow(ax, right(eo_new), (13.2, 4.0), "新增裂痕框", off=(0, -0.35))
arrow(ax, right(eo_uni), left(eo_geo), "框")
arrow(ax, right(eo_geo), left(eo_rea), "四邊形")
arrow(ax, (1.5, 5.6), (17.4, 10.0), "EO 影像（配對用）", off=(0.0, 0.5), color="#2e7d32", ls="--")
arrow(ax, (25.0, 5.8), (29.4, 13.0), "EO 裂痕旗標", off=(0.9, 1.9), color="#2e7d32", ls="--")
arrow(ax, bottom(ir_rea), top(out), "IR 預測＋根因", off=(0.0, 0.6))
arrow(ax, right(eo_rea), (28.2, 7.4), "EO 預測＋根因", off=(0.2, -0.5))
ax.text(0.2, 0.2, "實線：模組內資料流；綠色虛線：EO 與 IR 交換資訊的位置。EO 與 IR 不做特徵融合。",
        fontsize=9, color="#555555")
fig.savefig(OUT + "fig1_inference.png", dpi=200, bbox_inches="tight")

# ---------------- Figure 2: training ----------------
fig, ax = plt.subplots(figsize=(16, 9.5))
ax.set_xlim(0, 32); ax.set_ylim(0, 19); ax.axis("off")
tr = box(ax, 0.2, 8.2, 3.2, 2.6, "官方訓練集\n1,046 組 EO＋IR\n12 個拍攝群組", "#f2f2f2", bold=True)
te = box(ax, 0.2, 0.9, 3.2, 2.6, "官方測試集影像\n696 組（無標註）", "#f2f2f2", bold=True)
# IR detector
a1 = box(ax, 5.0, 15.6, 5.2, 2.2, "IR 模組偵測器\nYOLO11l-seg 960，80 epoch", IRC)
# IR classifier rounds
b0 = box(ax, 5.0, 11.8, 5.2, 2.6, "熱點分類器（第 0 輪）\nConvNeXt-Tiny，全資料\n＋溫度 logistic 融合", IRC)
b1 = box(ax, 11.6, 11.8, 5.4, 2.6, "測試集推論\n→ 多視角軌跡\n→ 全視角一致者為偽標籤", XC)
b2 = box(ax, 18.4, 11.8, 5.8, 2.6, "重訓分類器\n訓練集＋偽標籤裁切\n第 3 輪加 MMD（w=0.01）\n對齊測試 IR 裁切", IRC)
b3 = box(ax, 25.6, 11.8, 6.0, 2.6, "輸出\n第 1 輪 Tiny×3、第 2 輪 Tiny×3、\n第 3 輪 Tiny×3＋Small×2", IRC)
# EO
c1 = box(ax, 5.0, 6.6, 5.2, 2.6, "zoom-out 合成\n3×3 縮小拼接", EOC)
c2 = box(ax, 5.0, 3.6, 5.2, 2.6, "裂痕移植合成 600 張\n訓練裂痕 → 訓練背景\n校正、配色、羽化", EOC)
c3 = box(ax, 11.6, 1.0, 5.4, 2.8, "測試背景 copy-paste 600 張\n背景位置＝系統自己的\nS10 面板預測（不含答案）", EOC)
c4 = box(ax, 18.4, 4.0, 5.8, 2.8, "EO 裂痕偵測器 ×3\nYOLO11m-seg 1280，40 epoch\nbatch 2，mosaic 關閉", EOC)
d1 = box(ax, 18.4, 8.0, 5.8, 2.2, "根因代表句矩陣\n訓練標註句兩兩 BERTScore", "#f2f2f2")
arrow(ax, top(tr), left(a1), "影像＋多邊形", off=(-0.5, 1.6))
arrow(ax, (3.4, 10.0), left(b0), "模組裁切＋標籤", off=(0.2, 0.6))
arrow(ax, right(b0), left(b1), "權重")
arrow(ax, right(b1), left(b2), "偽標籤")
arrow(ax, right(b2), left(b3), "權重")
arrow(ax, (21.3, 14.4), (14.3, 14.4), "", style="-|>")
ax.text(17.8, 15.0, "以新分類器重排後的結果產生下一輪偽標籤（共 3 輪）", fontsize=8, ha="center", color="#1f4e79")
ax.plot([3.4, 11.0, 11.0], [3.0, 3.0, 11.0], color="#2e7d32", lw=1.1, ls="--")
arrow(ax, (11.0, 11.0), (12.4, 11.8), "", color="#2e7d32", ls="--")
ax.text(11.0, 7.4, "測試 IR\n裁切", fontsize=7.5, ha="center", color="#1f4e79", bbox=dict(fc="white", ec="none", pad=0.6))
arrow(ax, (3.4, 9.0), left(c1), "EO 影像＋標註", off=(0.1, -0.3))
arrow(ax, (3.4, 8.6), left(c2), "", off=(0, 0))
arrow(ax, (10.2, 4.2), (11.6, 3.2), "", off=(0, 0))
ax.text(10.9, 4.3, "裂痕來源\n同為訓練集", fontsize=7.5, color="#1f4e79")
arrow(ax, (3.4, 1.8), (11.6, 1.8), "測試 EO 影像", off=(-2.0, -0.35), color="#2e7d32", ls="--")
arrow(ax, right(c1), (18.4, 6.2), "合成圖", off=(1.0, 0.4))
arrow(ax, right(c2), (18.4, 5.2), "合成圖", off=(0.6, -0.4))
arrow(ax, right(c3), (18.4, 4.4), "合成圖", off=(0.0, -0.4))
arrow(ax, (3.4, 9.6), left(d1), "根因文字", off=(4.2, 0.0))
ax.text(0.2, 0.2, "綠色虛線：使用測試影像（無標註）的步驟，全部由程式自動執行，沒有人工檢視或修改。", fontsize=9, color="#555555")
fig.savefig(OUT + "fig2_training.png", dpi=200, bbox_inches="tight")
print("ok")
