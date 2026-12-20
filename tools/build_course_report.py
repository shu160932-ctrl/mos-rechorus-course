"""Build the Chinese course report PDF and result figure."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FONT = Path(r"C:\Windows\Fonts\simhei.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")


def make_chart() -> Path:
    data = pd.read_csv(ROOT / "results" / "course_results.csv")
    out = REPORT_DIR / "course_results.png"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), dpi=180)
    metrics = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]
    colors_ = ["#6979F8", "#45B8AC", "#F4A261"]
    for ax, (dataset, frame) in zip(axes, data.groupby("dataset", sort=False)):
        x = range(len(metrics))
        width = 0.23
        for idx, (_, row) in enumerate(frame.iterrows()):
            ax.bar([v + (idx - 1) * width for v in x], [row[m] for m in metrics], width, label=row["model"], color=colors_[idx])
        ax.set_title(dataset.replace("_Course", ""))
        ax.set_xticks(list(x), metrics, rotation=20)
        ax.set_ylim(0, max(frame[metrics].to_numpy().ravel()) * 1.22)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Course-scale test results (600 users, seed=2026)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _styles():
    pdfmetrics.registerFont(TTFont("CJK", str(FONT)))
    pdfmetrics.registerFont(TTFont("CJKBold", str(FONT_BOLD)))
    return {
        "title": ParagraphStyle("title", fontName="CJKBold", fontSize=20, leading=29, alignment=TA_CENTER, spaceAfter=18),
        "meta": ParagraphStyle("meta", fontName="CJK", fontSize=10.5, leading=18, alignment=TA_CENTER, spaceAfter=16),
        "h2": ParagraphStyle("h2", fontName="CJKBold", fontSize=14, leading=22, textColor=colors.HexColor("#1E3A5F"), spaceBefore=10, spaceAfter=7),
        "h3": ParagraphStyle("h3", fontName="CJKBold", fontSize=11.5, leading=18, textColor=colors.HexColor("#2C5F7C"), spaceBefore=7, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="CJK", fontSize=10, leading=17, alignment=TA_JUSTIFY, wordWrap="CJK", firstLineIndent=20, spaceAfter=6),
        "caption": ParagraphStyle("caption", fontName="CJK", fontSize=9, leading=14, alignment=TA_CENTER, textColor=colors.HexColor("#555555")),
    }


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("CJK", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawCentredString(A4[0] / 2, 1.05 * cm, f"{doc.page}")
    canvas.restoreState()


def _inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return text


def build_pdf() -> Path:
    styles = _styles()
    for heading in ("h2", "h3"):
        styles[heading].keepWithNext = True
    md = (REPORT_DIR / "报告正文.md").read_text(encoding="utf-8").splitlines()
    out = REPORT_DIR / "期末大作业报告-MoS复现.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=2.1 * cm, leftMargin=2.1 * cm, topMargin=1.8 * cm, bottomMargin=1.7 * cm, title=md[0].removeprefix("# "))
    story = []
    i = 0
    first_line = True
    figure = 0
    while i < len(md):
        line = md[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(_inline(line[2:]), styles["title"]))
            first_line = False
        elif line.startswith("## "):
            story.append(Paragraph(_inline(line[3:]), styles["h2"]))
        elif line.startswith("### "):
            story.append(Paragraph(_inline(line[4:]), styles["h3"]))
        elif line.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if match:
                image_path = REPORT_DIR / match.group(2)
                figure += 1
                asset = Image(str(image_path))
                scale = min(16.2 * cm / asset.imageWidth, 6.65 * cm / asset.imageHeight)
                asset.drawWidth = asset.imageWidth * scale
                asset.drawHeight = asset.imageHeight * scale
                caption = Paragraph(f"图{figure} {_inline(match.group(1))}", styles["caption"])
                story.append(KeepTogether([Spacer(1, 5), asset, caption]))
        elif line.startswith("|"):
            rows = []
            while i < len(md) and md[i].strip().startswith("|"):
                cells = [c.strip() for c in md[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            i -= 1
            table_data = [[Paragraph(_inline(cell), styles["caption"]) for cell in row] for row in rows]
            table = Table(table_data, repeatRows=1, colWidths=[3.2 * cm, 2.4 * cm, 2.25 * cm, 2.25 * cm, 2.25 * cm, 2.25 * cm])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE8F2")),
                ("FONTNAME", (0, 0), (-1, -1), "CJK"),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#9AAABD")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]))
            story.append(table)
            story.append(Spacer(1, 8))
        elif first_line or line.startswith("小组编号："):
            metadata = _inline(line).replace("　综合版代码仓库：", "<br/>综合版代码仓库：")
            metadata = re.sub(r"(https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/tree/main)$",
                              r'<link href="\1" color="#245886">\1</link>', metadata)
            story.append(Paragraph(metadata, styles["meta"]))
            first_line = False
        else:
            story.append(Paragraph(_inline(line), styles["body"]))
        i += 1
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out


if __name__ == "__main__":
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    make_chart()
    output = build_pdf()
    print(output)
