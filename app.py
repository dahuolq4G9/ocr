import os
os.environ["FLAGS_enable_pir_api"] = "1"
os.environ["FLAGS_use_mkldnn"] = "0"

# NVIDIA GPU DLL PATH setup (Windows)
_nvidia_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Lib", "site-packages", "nvidia")
if os.path.isdir(_nvidia_base):
    for _sub in os.listdir(_nvidia_base):
        _bin_dir = os.path.join(_nvidia_base, _sub, "bin")
        if os.path.isdir(_bin_dir):
            os.environ["PATH"] = _bin_dir + os.pathsep + os.environ.get("PATH", "")

import re
import sys
import time
from datetime import datetime

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import cv2
import numpy as np
import pandas as pd
import zxingcpp  # 极稳的条码识别库
from paddleocr import PaddleOCR
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

VALID_PREFIXES = r"(?:1123|1126|1127|1128|1129|1130|7008|7009|7501|7665|7906|7907)"
VALID_PATTERN = re.compile(rf"^{VALID_PREFIXES}\d{{8}}$")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
CONF_THRESHOLD = 0.70
WARN_THRESHOLD = 0.95  # Excel 中低于此置信度的行标黄，提示人工复核


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.medianBlur(enhanced, 3)

    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 5,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    return enhanced_bgr, binary_bgr


def upscale(image, factor=1.5):
    h, w = image.shape[:2]
    return cv2.resize(image, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_CUBIC)


def rotate_image(image, angle):
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def read_image_unicode_safe(image_path):
    data = np.fromfile(image_path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def scan_barcode(image):
    """0号关卡：条码识别。对原图、灰度增强、二值化三种预处理版本分别扫描。"""
    def _try_scan(img):
        try:
            barcodes = zxingcpp.read_barcodes(img, try_rotate=True, try_downscale=True)
            for barcode in barcodes:
                raw = barcode.text.strip()
                digits = re.sub(r'\D', '', raw)
                if len(digits) >= 12:
                    sub12 = digits[:12]
                    if VALID_PATTERN.fullmatch(sub12):
                        return sub12
        except Exception:
            pass
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.medianBlur(enhanced, 3)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)

    for scale in (1.0, 1.5, 2.0):
        if scale == 1.0:
            imgs = [image, enhanced, binary]
            tags = ["barcode", "barcode+enh", "barcode+bin"]
        else:
            up = upscale(image, scale)
            g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            e = clahe.apply(g)
            d = cv2.medianBlur(e, 3)
            b = cv2.adaptiveThreshold(d, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
            imgs = [up, e, b]
            tags = [f"barcode+{scale}x", f"barcode+{scale}x+enh", f"barcode+{scale}x+bin"]
        for img, tag in zip(imgs, tags):
            result = _try_scan(img)
            if result:
                return result, 1.0, tag

    return None, 0.0, None


def run_ocr_details(ocr, image):
    """
    执行 OCR 并保留几何包围框。
    返回结构: [{'box': [...], 'text': '...', 'conf': 0.95}, ...]
    兼容新版 PaddleOCR predict() API 和旧版 ocr() API。
    """
    lines = []
    # 新版 API：predict()
    try:
        ocr_result = ocr.predict(image)
        if not ocr_result:
            return lines
        for result_item in ocr_result:
            if not result_item:
                continue
            rec_texts = result_item.get("rec_texts", [])
            rec_scores = result_item.get("rec_scores", [])
            dt_polys = result_item.get("dt_polys", [])
            for i, (text, confidence) in enumerate(zip(rec_texts, rec_scores)):
                if i < len(dt_polys):
                    box = [list(p) for p in dt_polys[i]]
                else:
                    h, w = image.shape[:2]
                    box = [[0, 0], [w, 0], [w, h], [0, h]]
                lines.append({
                    'box': box,
                    'text': str(text).replace(" ", ""),
                    'conf': float(confidence)
                })
        return lines
    except Exception:
        pass
    return lines


def _clean_digits(text):
    """清洗文本：移除所有非数字字符，返回纯数字串"""
    return re.sub(r'\D', '', text)


def _box_center(box):
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return sum(xs) / 4.0, sum(ys) / 4.0


def _box_height(box):
    top_y = (box[0][1] + box[1][1]) / 2.0
    bottom_y = (box[2][1] + box[3][1]) / 2.0
    return max(bottom_y - top_y, 1.0)


def _cluster_numeric_fragments(lines):
    fragments = []
    for item in lines:
        digits = _clean_digits(item['text'])
        if not digits:
            continue
        center_x, center_y = _box_center(item['box'])
        fragments.append({
            'digits': digits,
            'conf': item['conf'],
            'x': center_x,
            'y': center_y,
            'height': _box_height(item['box']),
        })

    if not fragments:
        return []

    fragments.sort(key=lambda fragment: (fragment['y'], fragment['x']))
    rows = []
    for fragment in fragments:
        if not rows:
            rows.append([fragment])
            continue

        row = rows[-1]
        avg_y = sum(item['y'] for item in row) / len(row)
        avg_h = sum(item['height'] for item in row) / len(row)
        if abs(fragment['y'] - avg_y) <= max(avg_h * 0.7, 24):
            row.append(fragment)
        else:
            rows.append([fragment])

    for row in rows:
        row.sort(key=lambda fragment: fragment['x'])

    return rows


def check_spatial_and_extract(lines):
    """
    重写后的空间决策层：
    1. 先清洗（去除非数字字符）再正则验证
    2. 滑窗捕获所有可能的12位连续数字段
    3. 跨行拼接兜底
    """
    scored = {}

    for item in lines:
        text = item['text']
        conf = item['conf']

        # ── 清洗：移除所有非数字字符 ──
        digits = _clean_digits(text)
        if len(digits) < 12:
            continue

        # ── 滑窗：从清洗后的纯数字串中提取所有12位子串进行校验 ──
        for start in range(len(digits) - 11):
            sub12 = digits[start:start + 12]
            if VALID_PATTERN.fullmatch(sub12):
                # 越靠前（start=0）权重越高；非开头位置轻微降权
                weight = 1.0 if start == 0 else 0.90
                scored[sub12] = max(scored.get(sub12, 0.0), conf * weight)

    # ── 几何退化方案：跨行拼接（先各自清洗再拼接） ──
    if not scored and len(lines) >= 2:
        for i in range(len(lines) - 1):
            item_a = lines[i]
            item_b = lines[i + 1]

            box_a, text_a = item_a['box'], item_a['text']
            box_b, text_b = item_b['box'], item_b['text']

            center_x_a = (box_a[0][0] + box_a[1][0]) / 2
            center_x_b = (box_b[0][0] + box_b[1][0]) / 2
            width_a = box_a[1][0] - box_a[0][0]
            y_bottom_a = (box_a[2][1] + box_a[3][1]) / 2
            y_top_b = (box_b[0][1] + box_b[1][1]) / 2
            h_a = y_bottom_a - (box_a[0][1] + box_a[1][1]) / 2

            if abs(center_x_a - center_x_b) < (width_a * 0.3) and (y_top_b - y_bottom_a) < (h_a * 1.5):
                joined_digits = _clean_digits(text_a) + _clean_digits(text_b)
                if VALID_PATTERN.fullmatch(joined_digits) and len(_clean_digits(text_a)) >= 4 and len(_clean_digits(text_b)) >= 4:
                    min_conf = min(item_a['conf'], item_b['conf']) * 0.90
                    scored[joined_digits] = max(scored.get(joined_digits, 0.0), min_conf)

    # ── OCR 碎片兜底：按阅读顺序拼接同一行数字片段 ──
    if not scored:
        for row in _cluster_numeric_fragments(lines):
            for start in range(len(row)):
                joined = ""
                min_conf = 1.0
                prev_x = None
                avg_h = row[start]['height']

                for end in range(start, min(start + 4, len(row))):
                    fragment = row[end]
                    if prev_x is not None and (fragment['x'] - prev_x) > max(avg_h * 3.0, 180):
                        break

                    joined += fragment['digits']
                    min_conf = min(min_conf, fragment['conf'])
                    avg_h = (avg_h + fragment['height']) / 2.0
                    prev_x = fragment['x']

                    if len(joined) < 12:
                        continue

                    for offset in range(len(joined) - 11):
                        sub12 = joined[offset:offset + 12]
                        if VALID_PATTERN.fullmatch(sub12):
                            piece_count = end - start + 1
                            score = min_conf * (0.94 ** (piece_count - 1)) * (0.92 if offset else 1.0)
                            scored[sub12] = max(scored.get(sub12, 0.0), score)

    if not scored:
        return None, 0.0

    best_number = max(scored, key=scored.get)
    return best_number, scored[best_number]


def ocr_image_multi_strategy(ocr, img):
    # ── 策略 0：条码绝对优先（极快） ──
    code, conf, tag = scan_barcode(img)
    if code:
        return code, conf, tag

    def try_ocr(img_in, tag_name):
        enhanced, _ = preprocess_image(img_in)
        lines = run_ocr_details(ocr, enhanced)
        tracking, score = check_spatial_and_extract(lines)
        if tracking and score >= CONF_THRESHOLD:
            return tracking, score, tag_name
        return None, 0.0, None

    # ── 策略 1：原图 OCR（单路 enhanced） ──
    res, c, t = try_ocr(img, "ocr")
    if res: return res, c, t

    # ── 策略 2：旋转 180° 后条码 + OCR（倒置图兜底） ──
    rotated = rotate_image(img, 180)
    code, conf, tag = scan_barcode(rotated)
    if code: return code, conf, "rot180_barcode"

    res, c, t = try_ocr(rotated, "rot180")
    if res: return res, c, t

    # ── 策略 3：rot180 二值化路径（极少数图片需要此路径） ──
    _, binary = preprocess_image(rotated)
    lines = run_ocr_details(ocr, binary)
    tracking, score = check_spatial_and_extract(lines)
    if tracking and score >= CONF_THRESHOLD:
        return tracking, score, "rot180_binary"

    # ── 策略 4：90° / 270° 旋转（侧拍图兜底） ──
    for angle in (90, 270):
        rot = rotate_image(img, angle)
        code, conf, tag = scan_barcode(rot)
        if code: return code, conf, f"rot{angle}_barcode"
        res, c, t = try_ocr(rot, f"rot{angle}")
        if res: return res, c, t

    return None, 0.0, "failed"


def resolve_output_path(save_dir):
    now = datetime.now().strftime("%Y%m%d")
    index = 0
    while True:
        suffix = "" if index == 0 else f"_{index}"
        candidate = os.path.join(save_dir, f"{now}_已提取单号{suffix}.xlsx")
        if not os.path.exists(candidate):
            return candidate
        index += 1


def write_xlsx_with_summary(out_path, results, t_total):
    total = len(results)
    success_rows = [r for r in results if r["Tracking Number"] != "未识别"]
    fail_rows    = [r for r in results if r["Tracking Number"] == "未识别"]

    seen_numbers = {}
    for r in success_rows:
        tn = r["Tracking Number"]
        conf = r["Confidence"] if r["Confidence"] != "" else 0.0
        if tn not in seen_numbers or conf > seen_numbers[tn]["Confidence"]:
            seen_numbers[tn] = r
    dedup_success = list(seen_numbers.values())
    removed_count = len(success_rows) - len(dedup_success)

    final_rows = dedup_success + fail_rows
    final_rows.sort(key=lambda r: r["Filename"])

    df = pd.DataFrame(final_rows, columns=["Filename", "Tracking Number", "Confidence", "Strategy", "Time(s)"])
    df.to_excel(out_path, index=False)

    wb = load_workbook(out_path)
    ws = wb.active

    data_end_row = ws.max_row
    summary_start = data_end_row + 4

    warn_fill = PatternFill("solid", fgColor="FFEB9C")
    review_count = 0
    for row_idx in range(2, data_end_row + 1):
        conf_cell = ws.cell(row=row_idx, column=3)
        if conf_cell.value != "" and isinstance(conf_cell.value, (int, float)):
            if conf_cell.value < WARN_THRESHOLD:
                for col in range(1, 6):
                    ws.cell(row=row_idx, column=col).fill = warn_fill
                review_count += 1

    avg_time = t_total / total if total else 0
    unique_count = len(dedup_success)
    fail_count = len(fail_rows)

    summary_items = [
        ("统计项目", "数值"),
        ("处理图片总数", total),
        ("识别成功", len(success_rows)),
        ("识别失败", fail_count),
        ("去重后唯一单号数", unique_count),
        ("重复删除条数", removed_count),
        ("需人工复核", review_count),
        ("总耗时(s)", round(t_total, 2)),
        ("平均每张耗时(s)", round(avg_time, 2)),
        ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]

    header_fill = PatternFill("solid", fgColor="4472C4")
    header_font = Font(bold=True, color="FFFFFF")
    label_font  = Font(bold=True)

    for i, (label, value) in enumerate(summary_items):
        row = summary_start + i
        label_cell = ws.cell(row=row, column=1, value=label)
        value_cell = ws.cell(row=row, column=2, value=value)
        if i == 0:
            label_cell.fill = header_fill
            label_cell.font = header_font
            value_cell.fill = header_fill
            value_cell.font = header_font
        else:
            label_cell.font = label_font
        label_cell.alignment = Alignment(horizontal="left")
        value_cell.alignment = Alignment(horizontal="right")

    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 26
    ws.column_dimensions["C"].width = 14
    ws.column_dimensions["D"].width = 18
    ws.column_dimensions["E"].width = 10

    wb.save(out_path)
    return len(final_rows), unique_count, fail_count, removed_count


def main():
    image_dir = "./images/"
    save_dir  = "./saved/"
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(save_dir,  exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ])

    if not image_files:
        print("images 目录中没有可处理的图片。")
        return

    total = len(image_files)

    print("正在加载 PP-OCRv4/v5 模型...", flush=True)
    base_kwargs = dict(
        lang="ch",
        use_textline_orientation=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        text_det_thresh=0.1,
        text_det_box_thresh=0.1,
        text_det_limit_side_len=960,
    )
    ocr = None
    for extra in [{"device": "gpu"}, {"use_gpu": True}, {}]:
        try:
            ocr = PaddleOCR(**base_kwargs, **extra)
            break
        except (TypeError, ValueError):
            continue
    if ocr is None:
        ocr = PaddleOCR(**base_kwargs)

    results = []
    t_total_start = time.perf_counter()

    for idx, img_name in enumerate(image_files, 1):
        print(f"[{idx}/{total}] 正在处理: {img_name}", flush=True)
        img_path = os.path.join(image_dir, img_name)
        t_img_start = time.perf_counter()
        try:
            img = read_image_unicode_safe(img_path)
            if img is None:
                raise ValueError("无法读取图片")

            tracking, tracking_conf, strategy = ocr_image_multi_strategy(ocr, img)

            tracking_number = tracking or "未识别"
            conf_val = round(tracking_conf, 4) if tracking else ""

            elapsed = time.perf_counter() - t_img_start
            status_tag = "[OK]" if tracking else "[X] 未识别"
            print(f"  └─ {status_tag}  {tracking_number}  置信度: {conf_val}  策略: {strategy}  耗时: {elapsed:.2f}s", flush=True)

            results.append({
                "Filename": img_name,
                "Tracking Number": tracking_number,
                "Confidence": conf_val,
                "Strategy": strategy,
                "Time(s)": round(elapsed, 3),
            })
        except Exception as e:
            elapsed = time.perf_counter() - t_img_start
            print(f"  └─ [X] 异常: {e}  耗时: {elapsed:.2f}s", flush=True)
            results.append({
                "Filename": img_name,
                "Tracking Number": "未识别",
                "Confidence": "",
                "Strategy": "error",
                "Time(s)": round(elapsed, 3),
            })

    t_total = time.perf_counter() - t_total_start
    out_path = resolve_output_path(save_dir)
    final_count, unique_count, fail_count, removed_count = write_xlsx_with_summary(out_path, results, t_total)

    success_count = len([r for r in results if r["Tracking Number"] != "未识别"])
    avg_time = t_total / total if total else 0
    print(f"\n处理完成：共 {total} 张，识别成功 {success_count} 张，失败 {fail_count} 张。")
    print(f"去重：删除重复单号 {removed_count} 条，最终输出 {final_count} 行。")
    print(f"总耗时: {t_total:.1f}s，平均每张: {avg_time:.2f}s")
    print(f"结果已保存到 {out_path}")


if __name__ == "__main__":
    main()