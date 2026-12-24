"""CSV / JSON / PDF exports. No uploads or external reporting services."""

from dataclasses import asdict
from html import escape
import io
import json

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

from src.i18n import choose, tr
from src.pipeline import Analysis
from src.utils import ROOT, png_bytes


def summary(analysis: Analysis) -> dict:
    comp = analysis.compliance
    return {
        "people": len(comp.people),
        "hardhats": sum(d.class_id == 0 for d in analysis.inference.detections),
        "vests": sum(d.class_id == 2 for d in analysis.inference.detections),
        "detected_compliant": comp.compliant_count, "to_review": comp.review_count,
        "unassigned_equipment": len(comp.unassigned), "detected_compliance_rate": comp.detected_rate,
        "inference_ms": analysis.inference.inference_ms,
        "detector_ms": analysis.inference.detector_ms, "total_ms": analysis.total_ms,
    }


def person_records(analysis: Analysis, language="fr") -> list[dict]:
    records = []
    for p in analysis.compliance.people:
        records.append({
            tr("person_id", language): p.person.id,
            tr("person_conf", language): round(p.person.confidence, 4),
            tr("helmet", language): tr("yes" if p.hardhat else "no", language),
            tr("vest", language): tr("yes" if p.vest else "no", language),
            tr("status", language): tr(p.status, language),
            tr("helmet_conf", language): round(p.hardhat.confidence, 4) if p.hardhat else None,
            tr("vest_conf", language): round(p.vest.confidence, 4) if p.vest else None,
            tr("ambiguous", language): p.ambiguous,
            tr("partial", language): p.partial,
            tr("small", language): p.small,
        })
    return records


def csv_bytes(analysis: Analysis, language="fr") -> bytes:
    columns = [tr(k, language) for k in ("person_id", "person_conf", "helmet", "vest", "status",
               "helmet_conf", "vest_conf", "ambiguous", "partial", "small")]
    return pd.DataFrame(person_records(analysis, language), columns=columns).to_csv(index=False).encode("utf-8-sig")


def json_bytes(analysis: Analysis, model_info: dict, source_name: str, language="fr") -> bytes:
    model_info = analysis.model_info or model_info
    payload = {
        "schema_version": 1, "application": "SafeVision AI", "source": source_name,
        "analyzed_at": analysis.analyzed_at, "scope": "single_frame_detections_no_tracking",
        "thresholds": {"confidence": analysis.confidence, "nms_iou": analysis.iou},
        "timing_scope": "total includes detector, association and annotation; excludes file decoding and exports",
        "summary": summary(analysis), "model": model_info,
        "people": [{**asdict(p), "status": p.status} for p in analysis.compliance.people],
        "detections": [asdict(d) for d in analysis.inference.detections],
        "unassigned_equipment": [asdict(d) for d in analysis.compliance.unassigned],
        "ambiguous_equipment_ids": analysis.compliance.ambiguous_equipment,
        "limitations": tr("warning", language),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _pdf_image(rgb, max_width, max_height):
    height, width = rgb.shape[:2]
    scale = min(max_width / width, max_height / height)
    return Image(io.BytesIO(png_bytes(rgb)), width=width * scale, height=height * scale)


def pdf_bytes(analysis: Analysis, original, model_info: dict, source_name: str, language="fr") -> bytes:
    """Paginated A4 report with repeated table headers and both original images."""
    model_info = analysis.model_info or model_info
    stream = io.BytesIO()
    doc = SimpleDocTemplate(stream, pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title="SafeVision AI — PPE analysis", author="SafeVision AI")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Brand", fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=colors.HexColor("#0B1220")))
    styles.add(ParagraphStyle("SmallText", parent=styles["BodyText"], fontSize=8, leading=11))
    styles.add(ParagraphStyle("Cell", parent=styles["BodyText"], fontSize=7, leading=10))
    brand_text = [Paragraph("SAFEVISION AI", styles["Brand"]), Paragraph("Industrial Safety Intelligence", styles["BodyText"])]
    if (ROOT / "assets" / "logo.png").is_file():
        identity = Table([[Image(str(ROOT / "assets" / "logo.png"), width=16*mm, height=16*mm), brand_text]], colWidths=[22*mm, 156*mm])
        identity.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("LEFTPADDING", (0,0), (-1,-1), 0), ("RIGHTPADDING", (0,0), (-1,-1), 0)]))
        brand_header = [identity]
    else:
        brand_header = brand_text
    story = [*brand_header, Spacer(1, 6 * mm),
             Paragraph(escape(choose(language, "Rapport d’analyse", "Analysis report")), styles["Heading1"]),
             Paragraph(f"{escape(source_name[:160])}<br/>{escape(analysis.analyzed_at)}", styles["BodyText"]),
             Spacer(1, 3 * mm), Paragraph(escape(tr("warning", language)), styles["SmallText"])]
    for key, image in (("original", original), ("annotated", analysis.annotated)):
        story.append(KeepTogether([Paragraph(tr(key, language), styles["Heading2"]),
                                   _pdf_image(image, 178 * mm, 85 * mm)]))
    values = summary(analysis)
    labels = {"people": "people", "hardhats": "hardhats", "vests": "vests", "detected_compliant": "compliant",
              "to_review": "review", "unassigned_equipment": "unassigned"}
    rows = [[tr(label, language), str(values[key])] for key, label in labels.items()]
    rate = values["detected_compliance_rate"]
    rows += [[tr("rate", language), f"{rate:.1%}" if rate is not None else tr("none", language)],
             [tr("inference", language), f"{analysis.inference.inference_ms:.2f} ms"],
             [tr("total", language), f"{analysis.total_ms:.2f} ms"]]
    story += [Paragraph(choose(language, "Statistiques", "Statistics"), styles["Heading2"]), _table(rows, [112 * mm, 66 * mm])]
    story.append(Paragraph(tr("details", language), styles["Heading2"]))
    if analysis.compliance.people:
        keys = ("person_id", "person_conf", "helmet_conf", "vest_conf", "status")
        table_rows = [[Paragraph(escape(tr(k, language)), styles["Cell"]) for k in keys]]
        for p in analysis.compliance.people:
            flag_keys = [key for key, present in (("ambiguous", p.ambiguous), ("partial", p.partial), ("small", p.small)) if present]
            status = tr(p.status, language) + ("; " + ", ".join(tr(k, language) for k in flag_keys) if flag_keys else "")
            row = [p.person.id, f"{p.person.confidence:.1%}",
                   f"{p.hardhat.confidence:.1%}" if p.hardhat else "-",
                   f"{p.vest.confidence:.1%}" if p.vest else "-", status]
            table_rows.append([Paragraph(escape(v), styles["Cell"]) for v in row])
        story.append(_table(table_rows, [18 * mm, 25 * mm, 25 * mm, 25 * mm, 85 * mm], header=True))
    else:
        story.append(Paragraph(tr("none", language), styles["BodyText"]))
    input_size = int(model_info.get("input_size", 416))
    model_text = (f"{escape(model_info['architecture'])} · {escape(model_info['checkpoint'])} · CPU · "
                  f"{input_size} × {input_size}<br/>")
    model_text += f"Ultralytics {escape(str(model_info['ultralytics']))} · PyTorch {escape(str(model_info['torch']))}<br/>"
    model_text += f"SHA-256: {escape(model_info['sha256'])}<br/>"
    model_text += choose(language, "Seuil confiance", "Confidence threshold") + f": {analysis.confidence} · IoU NMS: {analysis.iou}"
    story += [Paragraph(choose(language, "Informations du modèle", "Model information"), styles["Heading2"]),
              Paragraph(model_text, styles["SmallText"]), Spacer(1, 4 * mm),
              Paragraph(escape(choose(language,
                  "Les temps excluent le décodage du fichier et les exports. Les identifiants sont propres à cette image ; aucun suivi d’identité n’est effectué.",
                  "Timings exclude file decoding and exports. IDs apply to this image only; no identity tracking is performed.")), styles["SmallText"])]

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52667C"))
        canvas.drawString(16 * mm, 10 * mm, "SafeVision AI | Human verification aid")
        canvas.drawRightString(194 * mm, 10 * mm, str(document.page))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return stream.getvalue()


def _table(rows, widths, header=False):
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    rules = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("FONTSIZE", (0, 0), (-1, -1), 9),
             ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
             ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#DCE3EB"))]
    if header:
        rules += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5"))]
    table.setStyle(TableStyle(rules))
    return table
