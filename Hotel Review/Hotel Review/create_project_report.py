import os
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


CSV_PATH = "hotel reviews.csv"
REPORT_PATH = "Hotel_Reviews_Project_Report.docx"
ASSET_DIR = "project_report_assets"


def text(value):
    """Escape text for WordprocessingML."""
    if pd.isna(value):
        return ""
    return escape(str(value))


def paragraph(body, content="", style=None, bold=False, italic=False):
    """Append a paragraph to the document body."""
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    bold_xml = "<w:b/>" if bold else ""
    italic_xml = "<w:i/>" if italic else ""
    preserve = ' xml:space="preserve"' if content.startswith(" ") or content.endswith(" ") else ""
    body.append(
        f"<w:p>{style_xml}<w:r><w:rPr>{bold_xml}{italic_xml}</w:rPr>"
        f"<w:t{preserve}>{text(content)}</w:t></w:r></w:p>"
    )


def bullet(body, content):
    """Append a simple bullet-style paragraph."""
    body.append(
        "<w:p><w:pPr><w:pStyle w:val=\"ListBullet\"/></w:pPr>"
        f"<w:r><w:t>{text(content)}</w:t></w:r></w:p>"
    )


def code_block(body, content):
    """Append a preformatted code or output block."""
    lines = str(content).splitlines() or [""]
    for line in lines:
        body.append(
            "<w:p><w:pPr><w:pStyle w:val=\"Code\"/></w:pPr>"
            f"<w:r><w:t xml:space=\"preserve\">{text(line)}</w:t></w:r></w:p>"
        )


def table(body, rows):
    """Append a basic table. Rows is a list of equally sized lists."""
    if not rows:
        return
    cols = len(rows[0])
    grid = "".join("<w:gridCol w:w=\"2400\"/>" for _ in range(cols))
    tbl_rows = []
    for row_index, row in enumerate(rows):
        cells = []
        for value in row:
            shading = "<w:shd w:fill=\"D9EAD3\"/>" if row_index == 0 else ""
            cells.append(
                "<w:tc><w:tcPr><w:tcW w:w=\"2400\" w:type=\"dxa\"/>"
                f"{shading}</w:tcPr><w:p><w:r><w:t>{text(value)}</w:t></w:r></w:p></w:tc>"
            )
        tbl_rows.append("<w:tr>" + "".join(cells) + "</w:tr>")
    body.append(
        "<w:tbl><w:tblPr><w:tblStyle w:val=\"TableGrid\"/>"
        "<w:tblW w:w=\"0\" w:type=\"auto\"/>"
        "<w:tblBorders>"
        "<w:top w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"B7B7B7\"/>"
        "<w:left w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"B7B7B7\"/>"
        "<w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"B7B7B7\"/>"
        "<w:right w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"B7B7B7\"/>"
        "<w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"B7B7B7\"/>"
        "<w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"B7B7B7\"/>"
        "</w:tblBorders></w:tblPr><w:tblGrid>"
        + grid
        + "</w:tblGrid>"
        + "".join(tbl_rows)
        + "</w:tbl>"
    )


def image(body, rid, caption, width_inches=6.4, height_inches=3.9):
    """Append an inline image and caption."""
    cx = int(width_inches * 914400)
    cy = int(height_inches * 914400)
    body.append(
        f"""
<w:p>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:effectExtent l="0" t="0" r="0" b="0"/>
        <wp:docPr id="{rid.replace('rId', '')}" name="Picture {rid.replace('rId', '')}"/>
        <wp:cNvGraphicFramePr>
          <a:graphicFrameLocks noChangeAspect="1"/>
        </wp:cNvGraphicFramePr>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr>
                <pic:cNvPr id="0" name="{text(caption)}"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip r:embed="{rid}"/>
                <a:stretch><a:fillRect/></a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""
    )
    paragraph(body, caption, style="Caption", italic=True)


def save_plots(reviews, clean_reviews, cm_df, accuracy_results):
    """Create and save all report figures."""
    os.makedirs(ASSET_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    rating_path = os.path.join(ASSET_DIR, "rating_distribution.png")
    plt.figure(figsize=(10, 6))
    sns.histplot(reviews["reviews.rating"].dropna(), bins=25, color="#3f7f93")
    plt.title("Distribution of Raw Review Ratings")
    plt.xlabel("Review rating")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(rating_path, dpi=180)
    plt.close()

    length_path = os.path.join(ASSET_DIR, "review_length_distribution.png")
    review_word_count = reviews["reviews.text"].fillna("").str.split().str.len()
    upper_limit = review_word_count.quantile(0.99)
    plt.figure(figsize=(10, 6))
    sns.histplot(review_word_count.clip(upper=upper_limit), bins=40, color="#d18f35")
    plt.title("Distribution of Review Lengths")
    plt.xlabel("Words per review, clipped at the 99th percentile")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(length_path, dpi=180)
    plt.close()

    target_path = os.path.join(ASSET_DIR, "clean_rating_class_distribution.png")
    plt.figure(figsize=(8, 5))
    sns.countplot(data=clean_reviews, x="rating_class", color="#3f7f93")
    plt.title("Cleaned Rating Class Distribution")
    plt.xlabel("Rating class")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(target_path, dpi=180)
    plt.close()

    cm_path = os.path.join(ASSET_DIR, "confusion_matrix.png")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="YlGnBu", cbar=False)
    plt.title("Naive Bayes Confusion Matrix")
    plt.xlabel("Predicted rating class")
    plt.ylabel("Actual rating class")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=180)
    plt.close()

    accuracy_path = os.path.join(ASSET_DIR, "accuracy_comparison.png")
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        data=accuracy_results,
        x="model",
        y="accuracy",
        hue="model",
        palette={"Majority baseline": "#8b8c89", "Naive Bayes": "#3f7f93"},
        legend=False,
    )
    plt.title("Testing Accuracy: Baseline vs. Naive Bayes")
    plt.xlabel("")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)
    plt.tight_layout()
    plt.savefig(accuracy_path, dpi=180)
    plt.close()

    return [rating_path, length_path, target_path, cm_path, accuracy_path]


def make_document_xml(body):
    """Wrap body XML in a complete Word document XML file."""
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
<w:body>
{''.join(body)}
<w:sectPr>
  <w:pgSz w:w="12240" w:h="15840"/>
  <w:pgMar w:top="1008" w:right="1008" w:bottom="1008" w:left="1008" w:header="720" w:footer="720" w:gutter="0"/>
</w:sectPr>
</w:body>
</w:document>"""


def make_styles_xml():
    """Create a compact styles file for the Word report."""
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="1F4E5F"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="280" w:after="120"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="30"/><w:color w:val="1F4E5F"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="220" w:after="80"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="25"/><w:color w:val="3F7F93"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Caption">
    <w:name w:val="Caption"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:i/><w:sz w:val="19"/><w:color w:val="666666"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Code">
    <w:name w:val="Code"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="0" w:after="0"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="18"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="ListBullet">
    <w:name w:val="List Bullet"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>
  </w:style>
  <w:style w:type="table" w:styleId="TableGrid">
    <w:name w:val="Table Grid"/>
    <w:tblPr><w:tblBorders>
      <w:top w:val="single" w:sz="4" w:color="B7B7B7"/>
      <w:left w:val="single" w:sz="4" w:color="B7B7B7"/>
      <w:bottom w:val="single" w:sz="4" w:color="B7B7B7"/>
      <w:right w:val="single" w:sz="4" w:color="B7B7B7"/>
      <w:insideH w:val="single" w:sz="4" w:color="B7B7B7"/>
      <w:insideV w:val="single" w:sz="4" w:color="B7B7B7"/>
    </w:tblBorders></w:tblPr>
  </w:style>
</w:styles>"""


def build_report():
    """Run the project analysis and create the Word report."""
    reviews = pd.read_csv(CSV_PATH)

    clean_reviews = reviews.copy()
    clean_reviews = clean_reviews[clean_reviews["reviews.rating"].notna()].copy()
    clean_reviews = clean_reviews[clean_reviews["reviews.rating"] != 0].copy()
    clean_reviews["reviews.text"] = clean_reviews["reviews.text"].fillna("").astype(str)
    clean_reviews = clean_reviews[clean_reviews["reviews.text"].str.strip() != ""].copy()
    clean_reviews["rating_normalized"] = np.where(
        clean_reviews["reviews.rating"] > 5,
        clean_reviews["reviews.rating"] / 2,
        clean_reviews["reviews.rating"],
    )
    clean_reviews["rating_class"] = (
        clean_reviews["rating_normalized"].round().clip(1, 5).astype(int)
    )

    X = clean_reviews["reviews.text"]
    y = clean_reviews["rating_class"]
    majority_class = y.mode()[0]
    full_baseline_accuracy = accuracy_score(y, np.repeat(majority_class, len(y)))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    vectorizer = CountVectorizer(
        stop_words="english",
        min_df=5,
        max_df=0.90,
        ngram_range=(1, 2),
    )
    X_train_dtm = vectorizer.fit_transform(X_train)
    X_test_dtm = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_dtm, y_train)
    y_pred = model.predict(X_test_dtm)

    baseline_test_class = y_train.mode()[0]
    baseline_test_accuracy = accuracy_score(
        y_test, np.repeat(baseline_test_class, len(y_test))
    )
    nb_test_accuracy = accuracy_score(y_test, y_pred)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    report_text = classification_report(y_test, y_pred, labels=labels, zero_division=0)
    accuracy_results = pd.DataFrame(
        {
            "model": ["Majority baseline", "Naive Bayes"],
            "accuracy": [baseline_test_accuracy, nb_test_accuracy],
        }
    )

    image_paths = save_plots(reviews, clean_reviews, cm_df, accuracy_results)

    numeric_describe = reviews.describe().round(2).T.reset_index()
    numeric_rows = [["Column", "Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]]
    for _, row in numeric_describe.iterrows():
        numeric_rows.append(
            [
                row["index"],
                row["count"],
                row["mean"],
                row["std"],
                row["min"],
                row["25%"],
                row["50%"],
                row["75%"],
                row["max"],
            ]
        )

    missing_rows = [["Column", "Missing values"]]
    for column in ["reviews.rating", "reviews.text", "name", "city", "province"]:
        missing_rows.append([column, int(reviews[column].isna().sum())])

    target_rows = [["Rating class", "Review count"]]
    for rating_class, count in clean_reviews["rating_class"].value_counts().sort_index().items():
        target_rows.append([rating_class, count])

    cm_rows = [["Actual \\ Predicted"] + labels]
    for actual_label, row in cm_df.iterrows():
        cm_rows.append([actual_label] + row.tolist())

    body = []
    paragraph(body, "Hotel Reviews Project Report", style="Title")
    paragraph(body, f"Generated on {datetime.now().strftime('%B %d, %Y')}")
    paragraph(
        body,
        "This report documents the full hotel review analysis project: data exploration, preprocessing, baseline modeling, Naive Bayes classification, visual evaluation, findings, and refinement recommendations.",
    )

    paragraph(body, "1. Project Objective", style="Heading1")
    paragraph(
        body,
        "The objective is to predict hotel review ratings from review text. The project uses reviews.text as the input feature and reviews.rating as the target variable. Because this is a supervised text classification task, the workflow includes data cleaning, conversion of text into a document-term matrix, model training, and evaluation on a held-out testing set.",
    )

    paragraph(body, "2. Dataset Overview", style="Heading1")
    paragraph(
        body,
        f"The file {CSV_PATH} contains {reviews.shape[0]:,} rows and {reviews.shape[1]:,} columns. The dataset includes hotel location fields, hotel names, review dates, reviewer details, review text, recommendation indicators, and rating scores.",
    )
    paragraph(body, "Key columns used in this project:", style="Heading2")
    bullet(body, "reviews.text: the customer-written review used as the predictive text feature.")
    bullet(body, "reviews.rating: the numeric hotel rating used as the target.")
    bullet(body, "name, city, province: supporting fields useful for context and exploration.")
    paragraph(body, "Missing-value check for selected columns:", style="Heading2")
    table(body, missing_rows)
    paragraph(body, "Pandas describe output for numeric columns:", style="Heading2")
    table(body, numeric_rows)

    paragraph(body, "3. Data Exploration", style="Heading1")
    paragraph(
        body,
        "The exploratory phase focused on the rating distribution and the length of review text. These two views reveal both target imbalance and the amount of language available to the model.",
    )
    image(body, "rId1", "Figure 1. Raw review rating distribution.", 6.4, 3.8)
    paragraph(
        body,
        "Figure 1 shows that the dataset is concentrated around high ratings, especially 4 and 5. This class imbalance is important because a model can achieve a noticeable accuracy by simply predicting the most common rating. The plot also shows zero ratings and a small number of values above 5, which require preprocessing decisions before modeling.",
    )
    image(body, "rId2", "Figure 2. Review length distribution.", 6.4, 3.8)
    paragraph(
        body,
        "Figure 2 shows that most reviews are short, while a smaller number of reviews are much longer. Short reviews provide fewer words for the model, while longer reviews may contain richer positive or negative sentiment signals. The long-tail pattern is typical for user-generated text.",
    )

    paragraph(body, "4. Data Preprocessing", style="Heading1")
    paragraph(
        body,
        "The preprocessing stage removed rows that could weaken or invalidate supervised modeling. Rows with rating score 0 were filtered out as required. Rows with empty review text were also removed because they provide no text signal. Rows with missing ratings were removed because supervised learning needs a known target label.",
    )
    paragraph(
        body,
        "A small number of raw ratings were above 5, indicating that part of the data may use a 10-point rating scale. To make the target consistent, ratings above 5 were divided by 2, then all ratings were rounded and clipped into 1-5 rating classes.",
    )
    table(
        body,
        [
            ["Preprocessing output", "Value"],
            ["Original rows", f"{len(reviews):,}"],
            ["Rows after preprocessing", f"{len(clean_reviews):,}"],
            ["Rows removed", f"{len(reviews) - len(clean_reviews):,}"],
            ["Final target classes", "1, 2, 3, 4, 5"],
        ],
    )
    paragraph(body, "Cleaned target distribution:", style="Heading2")
    table(body, target_rows)
    image(body, "rId3", "Figure 3. Rating classes after preprocessing.", 6.2, 3.8)

    paragraph(body, "5. Baseline Model", style="Heading1")
    paragraph(
        body,
        "A suitable baseline model is a majority-class classifier. This model always predicts the most common rating class and ignores the review text. It is appropriate because the dataset is imbalanced, so the baseline tells us how well a naive strategy can perform before using machine learning on the text.",
    )
    table(
        body,
        [
            ["Metric", "Value"],
            ["Majority class", majority_class],
            ["Baseline accuracy on cleaned data", f"{full_baseline_accuracy:.3f}"],
            ["Baseline accuracy on testing set", f"{baseline_test_accuracy:.3f}"],
        ],
    )

    paragraph(body, "6. Modeling Method", style="Heading1")
    paragraph(
        body,
        "The cleaned data was split into 80 percent training data and 20 percent testing data. Stratification preserved the class distribution in both sets. The review text was converted into document-term matrices using CountVectorizer with English stop-word removal, a minimum document frequency of 5, a maximum document frequency of 0.90, and both unigrams and bigrams.",
    )
    table(
        body,
        [
            ["Modeling output", "Value"],
            ["Training rows", f"{len(X_train):,}"],
            ["Testing rows", f"{len(X_test):,}"],
            ["Training document-term matrix", str(X_train_dtm.shape)],
            ["Testing document-term matrix", str(X_test_dtm.shape)],
            ["Model", "Multinomial Naive Bayes"],
            ["Naive Bayes testing accuracy", f"{nb_test_accuracy:.3f}"],
        ],
    )

    paragraph(body, "7. Confusion Matrix and Model Interpretation", style="Heading1")
    paragraph(
        body,
        "A confusion matrix compares actual classes against predicted classes. Rows represent the true rating classes, columns represent the predicted classes, diagonal cells are correct predictions, and off-diagonal cells are mistakes.",
    )
    table(body, cm_rows)
    image(body, "rId4", "Figure 4. Naive Bayes confusion matrix.", 6.0, 4.5)
    paragraph(
        body,
        "The confusion matrix shows that the model performs best on the most common and most sentiment-distinct classes, especially ratings 5 and 1. Many errors occur between neighboring classes, particularly 3, 4, and 5. This is understandable because moderately positive and strongly positive reviews often share similar words, making fine-grained rating prediction difficult.",
    )
    paragraph(body, "Classification report:", style="Heading2")
    code_block(body, report_text)

    paragraph(body, "8. Visualizing Model Effectiveness", style="Heading1")
    image(body, "rId5", "Figure 5. Testing accuracy comparison between baseline and Naive Bayes.", 6.2, 3.8)
    paragraph(
        body,
        f"The Naive Bayes model achieved a testing accuracy of {nb_test_accuracy:.3f}, compared with the majority baseline testing accuracy of {baseline_test_accuracy:.3f}. This improvement indicates that the review text contains meaningful predictive signal for hotel ratings.",
    )

    paragraph(body, "9. Main Code Summary", style="Heading1")
    paragraph(
        body,
        "The notebook contains fully commented code. The central modeling pipeline follows these steps:",
    )
    code_block(
        body,
        "clean_reviews = reviews[(reviews['reviews.rating'].notna()) &\n"
        "                        (reviews['reviews.rating'] != 0)].copy()\n"
        "clean_reviews['reviews.text'] = clean_reviews['reviews.text'].fillna('').astype(str)\n"
        "clean_reviews = clean_reviews[clean_reviews['reviews.text'].str.strip() != ''].copy()\n"
        "clean_reviews['rating_normalized'] = np.where(clean_reviews['reviews.rating'] > 5,\n"
        "                                               clean_reviews['reviews.rating'] / 2,\n"
        "                                               clean_reviews['reviews.rating'])\n"
        "clean_reviews['rating_class'] = clean_reviews['rating_normalized'].round().clip(1, 5).astype(int)\n\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20,\n"
        "                                                    random_state=42, stratify=y)\n"
        "vectorizer = CountVectorizer(stop_words='english', min_df=5, max_df=0.90,\n"
        "                             ngram_range=(1, 2))\n"
        "X_train_dtm = vectorizer.fit_transform(X_train)\n"
        "X_test_dtm = vectorizer.transform(X_test)\n"
        "model = MultinomialNB().fit(X_train_dtm, y_train)\n"
        "y_pred = model.predict(X_test_dtm)",
    )

    paragraph(body, "10. Conclusion", style="Heading1")
    paragraph(
        body,
        "The analysis found that hotel ratings are highly skewed toward positive reviews, and most review texts are relatively short. After removing zero ratings, empty reviews, and missing targets, the final modeling dataset contained a clean 1-5 rating target. The Naive Bayes model outperformed the majority-class baseline, showing that customer review text can be used to predict ratings better than a simple naive strategy. However, the model still struggles with middle ratings because the language of 3-star, 4-star, and 5-star reviews overlaps.",
    )

    paragraph(body, "11. Refinement Recommendations", style="Heading1")
    paragraph(
        body,
        "To improve the results, the next steps would include testing TF-IDF features, tuning vectorizer thresholds, comparing unigrams against bigrams, and trying stronger linear text classifiers such as logistic regression or linear support vector machines. Because the classes are imbalanced, macro F1-score should be monitored in addition to accuracy. Manual review of misclassified examples would also help identify whether mistakes come from sarcasm, mixed sentiment, very short reviews, or rating-scale inconsistencies.",
    )

    document_xml = make_document_xml(body)

    rels = [
        ("rId1", "media/rating_distribution.png"),
        ("rId2", "media/review_length_distribution.png"),
        ("rId3", "media/clean_rating_class_distribution.png"),
        ("rId4", "media/confusion_matrix.png"),
        ("rId5", "media/accuracy_comparison.png"),
    ]
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
            for rid, target in rels
        )
        + "</Relationships>"
    )

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

    package_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    with zipfile.ZipFile(REPORT_PATH, "w", zipfile.ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", content_types_xml)
        docx.writestr("_rels/.rels", package_rels_xml)
        docx.writestr("word/document.xml", document_xml)
        docx.writestr("word/styles.xml", make_styles_xml())
        docx.writestr("word/_rels/document.xml.rels", rels_xml)
        for image_path in image_paths:
            docx.write(image_path, f"word/media/{os.path.basename(image_path)}")

    print(f"Created {REPORT_PATH}")
    print(f"Naive Bayes testing accuracy: {nb_test_accuracy:.3f}")
    print(f"Baseline testing accuracy: {baseline_test_accuracy:.3f}")


if __name__ == "__main__":
    build_report()
