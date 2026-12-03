"""Write the focused three-model metrics report as JSON, Markdown and PDF."""

import json
from pathlib import Path
from html import escape


NAMES = {"tfidf": "Обычный TF-IDF", "embeddings": "Embeddings FRIDA", "hybrid": "TF-IDF + embeddings FRIDA"}


def names_for(report):
    label = report["encoder"]["model_name"].rsplit("/", 1)[-1]
    return {"tfidf": "Обычный TF-IDF", "embeddings": f"Embeddings {label}",
            "hybrid": f"TF-IDF + embeddings {label}"}


def main_description(report):
    label = report["encoder"]["model_name"].rsplit("/", 1)[-1]
    params = report["results"]["hybrid"]["params"]
    embedding = label if params["alpha"] == 1 else f"{params['alpha']:g} × {label}"
    return f"[TF-IDF, {embedding}], C={params['C']:g}"


def write_metrics(report, report_dir=Path("reports"), pdf_path=Path("output/pdf/metrics.pdf"), write_pdf=True):
    names = names_for(report)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Метрики трёх классификаторов", "",
             f"Основная модель: {main_description(report)}. Все варианты используют одинаковые группы песен в train/test.", "",
             f"Train: {report['splits']['train']['fragments']} фрагмента. Test: {report['splits']['test']['fragments']} фрагментов. CV: {report['cv_folds']} фолдов.", "",
             "| Модель | CV macro F1 | CV std | Test macro F1 | Accuracy | Верно | Ошибок |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method, result in report["results"].items():
        lines.append(f"| {names[method]} | {result['cv_macro_f1']:.4f} | {result['cv_std']:.4f} | {result['test_macro_f1']:.4f} | {result['test_accuracy']:.2%} | {result['correct']} | {result['errors']} |")
    lines += ["", "## Метрики по исполнителям", "", "| Модель | Исполнитель | Precision | Recall | F1 | Support |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for method, result in report["results"].items():
        for artist in report["artists"]:
            row = result["classification_report"][artist]
            lines.append(f"| {names[method]} | {artist} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |")
    lines += ["", "## Усреднённые показатели", "", "| Модель | Усреднение | Precision | Recall | F1 |", "| --- | --- | ---: | ---: | ---: |"]
    for method, result in report["results"].items():
        for avg in ("macro avg", "weighted avg"):
            row = result["classification_report"][avg]
            lines.append(f"| {names[method]} | {avg} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} |")
    lines += ["", "## Матрицы ошибок", "", "Строки - истинный исполнитель, столбцы - предсказанный."]
    for method, result in report["results"].items():
        lines += ["", "### " + names[method], "", "| Истинный / предсказанный | " + " | ".join(report["artists"]) + " |", "| --- | ---: | ---: | ---: |"]
        for artist, counts in zip(report["artists"], result["confusion_matrix"]):
            lines.append("| " + artist + " | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "## CV по фолдам и параметры", "", "| Модель | Фолд 1 | Фолд 2 | Фолд 3 | Фолд 4 | Фолд 5 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, result in report["results"].items():
        lines.append("| " + names[method] + " | " + " | ".join(f"{v:.4f}" for v in result["cv_fold_macro_f1"]) + " |")
    for method, result in report["results"].items():
        lines += ["", f"Параметры {names[method]}: `{json.dumps(result['params'])}`", ""]
    lines += ["Параметры зафиксированы по предыдущим экспериментам. Основное объединение выбрано по запросу пользователя; CV здесь оценивает фиксированные настройки, без нового подбора.", "",
              "Test уже использовался при сравнении вариантов. Для независимой финальной оценки нужны новые песни. CV std - разброс фолдов, а не доверительный интервал.", ""]
    (report_dir / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    if write_pdf:
        write_pdf_report(report, pdf_path)


def write_pdf_report(report, path):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

    names = names_for(report)
    label = report["encoder"]["model_name"].rsplit("/", 1)[-1]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # DejaVu is bundled with reportlab on many installations; also support
    # the fonts installed on this Mac and common Linux locations.
    candidates = [Path("/Library/Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
                  Path(__import__("reportlab").__file__).parent / "fonts"]
    font_dir = next((p for p in candidates if (p / "DejaVuSans.ttf").exists()
                     and (p / "DejaVuSans-Bold.ttf").exists()), None)
    if font_dir is None:
        raise ValueError("Для PDF нужны шрифты DejaVuSans.ttf и DejaVuSans-Bold.ttf.")
    pdfmetrics.registerFont(TTFont("Metrics", str(font_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("Metrics-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("Metrics", normal="Metrics", bold="Metrics-Bold", italic="Metrics", boldItalic="Metrics-Bold")
    ink, teal, pale = colors.HexColor("#173047"), colors.HexColor("#087E8B"), colors.HexColor("#F0F5F8")
    width = A4[0] - 80
    styles = {
        "title": ParagraphStyle("title", fontName="Metrics-Bold", fontSize=21, leading=26, textColor=ink, spaceAfter=14),
        "heading": ParagraphStyle("heading", fontName="Metrics-Bold", fontSize=13, leading=17, textColor=ink, spaceAfter=9),
        "body": ParagraphStyle("body", fontName="Metrics", fontSize=9, leading=13, textColor=ink, spaceAfter=9),
        "cell": ParagraphStyle("cell", fontName="Metrics", fontSize=8, leading=11, textColor=ink),
        "header": ParagraphStyle("header", fontName="Metrics-Bold", fontSize=7.6, leading=10.5, textColor=colors.white),
    }

    def paragraph(text, style="body"):
        return Paragraph(str(text).replace("—", "-").replace("–", "-").replace("‑", "-"), styles[style])

    def table(headers, rows, widths):
        cells = [[paragraph(escape(str(v)), "header") for v in headers]]
        cells += [[paragraph(escape(str(v)), "cell") for v in row] for row in rows]
        result = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ink), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, 0), 1, teal),
            ("LINEBELOW", (0, 1), (-1, -1), .35, colors.HexColor("#D9E2E9")),
        ]))
        return result

    story = [paragraph("Метрики классификатора<br/>исполнителя", "title"),
             paragraph(f"Обычный TF-IDF, embeddings {label} и их объединение", "heading"),
             paragraph(f"Основная модель: <b>{main_description(report)}</b>. Во всех вариантах логистическая регрессия с балансировкой классов. TF-IDF использует слова и пары слов, без лемматизации."),
             paragraph(f"Train: <b>{report['splits']['train']['fragments']}</b> фрагмента. Test: <b>{report['splits']['test']['fragments']}</b> фрагментов. CV: {report['cv_folds']} фолдов. Песни одной группы не пересекаются между обучением и проверкой.")]
    rows = [[names[m], f"{r['cv_macro_f1']:.4f}", f"{r['test_macro_f1']:.4f}", f"{r['test_accuracy']:.2%}", r["correct"], r["errors"]]
            for m, r in report["results"].items()]
    story += [table(["Модель", "CV macro F1", "Test macro F1", "Accuracy", "Верно", "Ошибок"], rows,
                    [173, 75, 80, 74, 55, width-457]), Spacer(1, 16), paragraph("Метрики по исполнителям", "heading")]
    rows = []
    for method, result in report["results"].items():
        for artist in report["artists"]:
            r = result["classification_report"][artist]
            rows.append([names[method], artist, f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1-score']:.4f}", int(r["support"])])
    story += [table(["Модель", "Исполнитель", "Precision", "Recall", "F1", "Support"], rows,
                    [173, 125, 58, 56, 54, width-466]), Spacer(1, 10),
              paragraph("Support - число test-фрагментов исполнителя. Precision - точность отнесения к классу; recall - полнота распознавания класса; F1 - их гармоническое среднее."),
              PageBreak(), paragraph("Матрицы ошибок", "title"),
              paragraph("Строки - истинный исполнитель, столбцы - предсказанный. Диагональ содержит верные ответы; остальные клетки - ошибки.")]
    for method, result in report["results"].items():
        story += [paragraph(names[method], "heading"),
                  table(["Истинный / предсказанный"] + report["artists"],
                        [[a] + row for a, row in zip(report["artists"], result["confusion_matrix"])],
                        [197, 90, 90, width-377]), Spacer(1, 24)]
    story += [paragraph("Каждая матрица охватывает все тестовые фрагменты. Порядок классов одинаков для трёх вариантов."),
              PageBreak(), paragraph("CV, параметры и средние метрики", "title"),
              paragraph("CV оценивает фиксированные параметры внутри train. Нового подбора гиперпараметров или выбора семейства модели в этом запуске нет.")]
    rows = [[names[m]] + [f"{v:.4f}" for v in r["cv_fold_macro_f1"]] + [f"{r['cv_std']:.4f}"] for m, r in report["results"].items()]
    headers = ["Модель"] + [f"Фолд {i+1}" for i in range(report["cv_folds"])] + ["CV std"]
    widths = [173] + [(width-173)/(report["cv_folds"]+1)] * (report["cv_folds"]+1)
    story += [table(headers, rows, widths), Spacer(1, 15), paragraph("Macro и weighted на test", "heading")]
    rows = []
    for method, result in report["results"].items():
        for average in ("macro avg", "weighted avg"):
            r = result["classification_report"][average]
            rows.append([names[method], "Macro" if average == "macro avg" else "Weighted", f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1-score']:.4f}"])
    story += [table(["Модель", "Усреднение", "Precision", "Recall", "F1"], rows, [173, 105, 80, 80, width-438]),
              Spacer(1, 10), paragraph("Macro даёт равный вес исполнителям; weighted учитывает количество их фрагментов. CV std - разброс оценок фолдов, а не доверительный интервал."),
              paragraph("Зафиксированные параметры", "heading"),
              paragraph(" ".join(
                  f"{names[method]}: C={params['C']:g}, tol={params['tol']:g}" +
                  (f", alpha={params['alpha']:g}." if method == "hybrid" else ".")
                  for method, params in ((method, result["params"]) for method, result in report["results"].items()))),
              paragraph(f"{label} фиксирована, вектор - {report['encoding']['dimensions']} чисел; "
                        f"префикс {escape(report['encoder']['prefix'])}; pooling: {report['encoder']['pooling']}; L2-нормализация."),
              paragraph("Основное объединение выбрано по запросу пользователя после предыдущих экспериментов. Test уже использовался при сравнении вариантов; для независимой финальной оценки нужны новые песни.")]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Metrics", 7)
        canvas.setFillColor(colors.HexColor("#627180"))
        canvas.drawString(40, 24, f"TF-IDF / {label} / TF-IDF + {label}")
        canvas.drawRightString(A4[0]-40, 24, f"Стр. {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=45,
                      title=f"Метрики: TF-IDF, {label} и их объединение", author="ML Generator Text").build(story, onFirstPage=footer, onLaterPages=footer)
