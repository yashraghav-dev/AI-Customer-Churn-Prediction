from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4


def generate_pdf(customer_id, report):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title="AI Customer Retention Report"
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph(
            "AI Customer Retention Report",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"Customer ID: {escape(str(customer_id))}",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            datetime.now().strftime(
                "Generated on: %d-%m-%Y %H:%M"
            ),
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    for line in report.splitlines():

        if line.strip():
            story.append(
                Paragraph(
                    escape(line),
                    styles["BodyText"]
                )
            )
        else:
            story.append(Spacer(1, 8))

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()