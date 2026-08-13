# -*- coding: utf-8 -*-
"""
خادم استخراج بيانات الهوية (OCR) لمنصة زاول
=================================================
يستقبل صورة هوية/إقامة، يشغّل عليها Tesseract (عبر pytesseract) بدعم
العربية + الإنجليزية على عدة نُسخ معالجة من نفس الصورة، ويصوّت على
النتيجة الأكثر اتساقاً، ثم يستخرج رقم الهوية وتاريخ الميلاد الميلادي
ويعيدهما كـ JSON للواجهة الأمامية (zawil.html).

التشغيل محلياً:
    pip install -r requirements.txt
    python app.py
ثم الواجهة الأمامية تستدعي: POST http://<server-host>:5000/api/ocr

المتطلبات على مستوى نظام التشغيل (غير مكتبات بايثون):
    Tesseract OCR نفسه + حزمتا اللغة العربية والإنجليزية، مثال على أوبنتو/دبيان:
        sudo apt-get update
        sudo apt-get install -y tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng
"""

import io
import re
import logging
from collections import Counter

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageOps, ImageFilter
import pytesseract

app = Flask(__name__)

# ---------------------------------------------------------------------------
# إعداد CORS: عدّل allowed origins حسب النطاق الذي سيُستضاف عليه ملف الواجهة
# الأمامية (zawil.html) في الإنتاج. "*" مناسب للتجربة المحلية فقط.
# ---------------------------------------------------------------------------
CORS(app, resources={r"/api/*": {"origins": "*"}})

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("zawil-ocr")

MAX_UPLOAD_MB = 12
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ============================================================================
#  1. توليد عدة نسخ معالجة من نفس الصورة (Ensemble)
#     صور الهوية الصغيرة/المصغّرة (لقطة شاشة، صورة مضغوطة) لا يوجد لها حجم أو
#     تباين "مثالي" واحد يعطي أفضل قراءة دائماً — فروق طفيفة في التكبير أو نوع
#     المعالجة قد تُصحّح رقماً وتُفسد آخر. لذلك نُشغّل OCR على عدة نسخ مختلفة
#     من نفس الصورة (مقاسات + طرق معالجة مختلفة) ثم "نصوّت" على النتيجة
#     الأكثر اتساقاً بدل الاعتماد على قراءة واحدة قد تكون عرضة للخطأ.
#     للصور عالية الدقة أصلاً (كصورة كاميرا حقيقية) نكتفي بعدد أقل من النسخ
#     لأن القراءة الأولى تكون غالباً دقيقة أصلاً ولا حاجة لتكبير مبالغ فيه.
# ============================================================================
def _resize_to_width(img: Image.Image, target_width: int) -> Image.Image:
    w, h = img.size
    scale = max(0.2, min(8, target_width / w))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return img.resize((nw, nh), Image.LANCZOS)


def generate_variants(img: Image.Image):
    img = ImageOps.exif_transpose(img)  # تصحيح الدوران حسب بيانات EXIF إن وجدت
    w, _ = img.size

    if w >= 1200:
        # صورة عالية الدقة أصلاً (مثل صورة كاميرا حقيقية): نسختان كافيتان
        target_widths = [w, int(w * 1.3)]
    else:
        # صورة صغيرة (لقطة شاشة/صورة مصغّرة): نحتاج أكثر من مقاس واحد لتعويض
        # ضعف الدقة، دون المبالغة في العدد حفاظاً على زمن استجابة معقول
        target_widths = [int(w * 3.2), int(w * 5.5)]

    variants = []
    for tw in target_widths:
        base = _resize_to_width(img, tw).convert("L")
        # نسخة: رفع تباين تلقائي + شحذ
        v1 = ImageOps.autocontrast(base, cutoff=1).filter(ImageFilter.SHARPEN)
        variants.append(v1)
        # نسخة ثانية: تحويل ثنائي (أبيض/أسود) لفصل النص عن الخلفية المزخرفة
        v2 = base.point(lambda p: 255 if p > 140 else 0)
        variants.append(v2)
    return variants


# ============================================================================
#  2. تطبيع الأرقام العربية الشرقية/الفارسية إلى أرقام غربية (0-9)
#     مهم لأن \d في Python (وفي JS) لا يطابق إلا الأرقام الغربية افتراضياً
# ============================================================================
_EASTERN = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN = "۰۱۲۳۴۵۶۷۸۹"


def normalize_digits(text: str) -> str:
    out = []
    for ch in text:
        if ch in _EASTERN:
            out.append(str(_EASTERN.index(ch)))
        elif ch in _PERSIAN:
            out.append(str(_PERSIAN.index(ch)))
        else:
            out.append(ch)
    return "".join(out)


# ============================================================================
#  3. استخراج رقم الهوية من نص قراءة واحدة (8-10 أرقام تبدأ بـ 1 أو 2، وفق
#     اصطلاح الهوية الوطنية/الإقامة السعودية)
# ============================================================================
def extract_id_candidates(text: str):
    candidates = re.findall(r"\b([12]\d{7,9})\b", text)
    preferred = [c for c in candidates if len(c) in (9, 10)]
    return preferred or candidates


# ============================================================================
#  4. استخراج مرشّحي تاريخ الميلاد من نص قراءة واحدة
#     لا نعتمد على نص التسمية ("DOB") لأنه يتلف بسهولة بالـ OCR على الصور
#     منخفضة الدقة (يظهر أحياناً كـ "008" أو ما شابه). بدلاً من ذلك نجمع كل
#     تواريخ DD/MM/YYYY الميلادية الصالحة الموجودة في النص (تُقرأ فقط من
#     الشق الإنجليزي، لأن التاريخ العربي على البطاقة هجري بأرقام شرقية ولا
#     يطابق نمط \d الغربي) ونأخذ **الأقدم زمنياً** كتاريخ ميلاد، لأن تاريخ
#     الميلاد يسبق دائماً تاريخ انتهاء الهوية.
# ============================================================================
def extract_dob_candidate(text: str):
    dates = re.findall(r"\b(\d{2})[/\-.](\d{2})[/\-.](\d{4})\b", text)
    valid = []
    for d, m, y in dates:
        di, mi, yi = int(d), int(m), int(y)
        if 1900 <= yi <= 2099 and 1 <= mi <= 12 and 1 <= di <= 31:
            valid.append((yi, mi, di))
    if not valid:
        return None
    valid.sort()
    return valid[0]  # (year, month, day) الأقدم زمنياً


# ============================================================================
#  5. تشغيل القراءة على كل النسخ المُعالجة والتصويت على أفضل نتيجة
#     رقم الهوية: أكثر رقم متكرر عبر كل النسخ (يظهر الرقم عادة أكثر من مرة
#     على البطاقة نفسها: بجانب "الرقم/No" وفي شريط الباركود النصي).
#     تاريخ الميلاد: نصوّت على كل عنصر (يوم/شهر/سنة) على حدة بدل التاريخ
#     ككل، لأن الملاحظة العملية أن الشهر واليوم عادة يُقرآن بثبات أكبر من
#     السنة على الصور الرديئة، والتصويت الكلي على التاريخ كوحدة واحدة يهدر
#     هذا الثبات الجزئي.
# ============================================================================
def run_ocr_ensemble(img: Image.Image):
    variants = generate_variants(img)

    id_votes = Counter()
    year_votes, month_votes, day_votes = Counter(), Counter(), Counter()
    all_raw_text = []

    for variant in variants:
        raw = pytesseract.image_to_string(variant, lang="ara+eng", config="--psm 6 --oem 1")
        norm = normalize_digits(raw)
        all_raw_text.append(raw)

        for val in Counter(extract_id_candidates(norm)):
            id_votes[val] += 1

        dob_candidate = extract_dob_candidate(norm)
        if dob_candidate:
            y, m, d = dob_candidate
            year_votes[y] += 1
            month_votes[m] += 1
            day_votes[d] += 1

    id_number = id_votes.most_common(1)[0][0] if id_votes else None

    dob = None
    if year_votes and month_votes and day_votes:
        y = year_votes.most_common(1)[0][0]
        m = month_votes.most_common(1)[0][0]
        d = day_votes.most_common(1)[0][0]
        dob = f"{y:04d}-{m:02d}-{d:02d}"

    return id_number, dob, "\n---\n".join(all_raw_text)


# ============================================================================
#  5. نقطة النهاية (Endpoint)
# ============================================================================
@app.route("/api/ocr", methods=["POST"])
def ocr_endpoint():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "لم يتم إرفاق صورة (الحقل المتوقع: image)"}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"success": False, "error": "الملف المرفق فارغ"}), 400

    try:
        img = Image.open(io.BytesIO(file.read()))
    except Exception:
        return jsonify({"success": False, "error": "تعذّر فتح الصورة، تأكد من صيغة الملف"}), 400

    try:
        id_number, dob, raw_text = run_ocr_ensemble(img)

        logger.info("OCR result -> id=%s dob=%s", id_number, dob)

        return jsonify({
            "success": True,
            "id": id_number,
            "dob": dob,
            # raw_text مفيد أثناء التطوير/تشخيص الأعطال فقط، يمكن حذفه في الإنتاج
            "raw_text": raw_text,
        })
    except pytesseract.TesseractNotFoundError:
        logger.exception("Tesseract غير مثبّت على الخادم")
        return jsonify({
            "success": False,
            "error": "محرك Tesseract غير مثبّت على الخادم. راجع تعليمات التثبيت في README."
        }), 500
    except Exception as e:
        logger.exception("خطأ أثناء معالجة OCR")
        return jsonify({"success": False, "error": f"خطأ داخلي أثناء المعالجة: {e}"}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    # للتطوير المحلي فقط. في الإنتاج استخدم gunicorn/uwsgi خلف Nginx، راجع README.
    app.run(host="0.0.0.0", port=5000, debug=False)
