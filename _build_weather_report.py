from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
METRICS = json.loads((REPORTS / "weather_model_metrics.json").read_text(encoding="utf-8"))
OUT = REPORTS / "Bao_cao_do_an_du_bao_thoi_tiet.docx"
NAVY = "173F67"
BLUE = "167FBD"
PALE = "EAF5FC"
PALE2 = "F4F9FD"
INK = "243B53"
GRAY = "5B6B7A"
WHITE = "FFFFFF"

doc = Document()
section = doc.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.35)
section.bottom_margin = Cm(2.35)
section.left_margin = Cm(2.6)
section.right_margin = Cm(2.3)
section.different_first_page_header_footer = True

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor.from_string(INK)
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.paragraph_format.line_spacing = 1.15
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

title_style = styles["Title"]
for border in title_style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
    border.set(qn("w:val"), "nil")

for style_name, size, color, before, after in [
    ("Title", 22, NAVY, 0, 12),
    ("Heading 1", 16, NAVY, 16, 7),
    ("Heading 2", 13, BLUE, 11, 5),
    ("Heading 3", 12, NAVY, 8, 4),
]:
    style = styles[style_name]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor.from_string(color)
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.keep_with_next = True

caption_style = styles["Caption"]
caption_style.font.name = "Times New Roman"
caption_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
caption_style.font.size = Pt(10)
caption_style.font.italic = True
caption_style.font.color.rgb = RGBColor.from_string(GRAY)
caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
caption_style.paragraph_format.space_before = Pt(3)
caption_style.paragraph_format.space_after = Pt(10)
caption_style.paragraph_format.keep_with_next = True

for candidate in ["List Bullet", "List Number"]:
    st = styles[candidate]
    st.font.name = "Times New Roman"
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(12)

def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=105, bottom=90, end=105) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for edge, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_table(headers, rows, widths=None, font_size=10.5):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.style = "Table Grid"
    for idx, text in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = str(text)
        set_cell_shading(cell, NAVY)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        for p in cell.paragraphs:
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.name = "Times New Roman"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
                run.font.size = Pt(font_size)
                run.font.bold = True
                run.font.color.rgb = RGBColor.from_string(WHITE)
    for ridx, values in enumerate(rows):
        cells = table.add_row().cells
        for cidx, value in enumerate(values):
            cells[cidx].text = str(value)
            cells[cidx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cells[cidx])
            if ridx % 2 == 1:
                set_cell_shading(cells[cidx], PALE2)
            for p in cells[cidx].paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
                    run.font.size = Pt(font_size)
                    run.font.color.rgb = RGBColor.from_string(INK)
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def para(text="", style=None, align=None, bold_prefix=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if bold_prefix and text.startswith(bold_prefix):
        p.add_run(bold_prefix).bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)
    return p


def bullet(text):
    return para(text, style="List Bullet")


def marker(p, name):
    p.add_run(f"[[{name}]]")


def figure(filename, caption, width=6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(REPORTS / filename), width=Inches(width))
    cp = doc.add_paragraph(caption, style="Caption")
    cp.paragraph_format.keep_with_next = False


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), BLUE)
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    run.append(rpr)
    text_node = OxmlElement("w:t")
    text_node.text = text
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def page_field(paragraph):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    paragraph._p.append(fld)


# Header and footer
header = section.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = header.add_run("ĐỒ ÁN HỌC MÁY  |  DỰ BÁO THỜI TIẾT")
hr.font.name = "Times New Roman"
hr.font.size = Pt(9)
hr.font.color.rgb = RGBColor.from_string(GRAY)
footer = section.footer.paragraphs[0]
footer.style = "Normal"
fr = footer.add_run("Ứng dụng dự báo thời tiết kết hợp học máy")
fr.font.name = "Times New Roman"
fr.font.size = Pt(9)
fr.font.color.rgb = RGBColor.from_string(GRAY)
tab = OxmlElement("w:ptab")
for attribute, value in (("alignment", "right"), ("relativeTo", "margin"), ("leader", "none")):
    tab.set(qn("w:" + attribute), value)
footer.add_run()._r.append(tab)
page_field(footer)

# Cover
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(24)
r = p.add_run("[TÊN TRƯỜNG / CƠ SỞ ĐÀO TẠO]")
r.bold = True
r.font.size = Pt(14)
r.font.color.rgb = RGBColor.from_string(NAVY)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(55)
r = p.add_run("[KHOA / BỘ MÔN]")
r.font.size = Pt(12)
r.font.color.rgb = RGBColor.from_string(GRAY)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(20)
r = p.add_run("BÁO CÁO ĐỒ ÁN HỌC MÁY")
r.bold = True
r.font.size = Pt(18)
r.font.color.rgb = RGBColor.from_string(BLUE)

p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(17)
p.add_run("ỨNG DỤNG DỰ BÁO THỜI TIẾT\nKẾT HỢP HỌC MÁY")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
r = p.add_run("Dự báo nhiệt độ cao nhất ngày kế tiếp bằng Random Forest")
r.italic = True
r.font.size = Pt(13)
r.font.color.rgb = RGBColor.from_string(GRAY)

doc.add_paragraph().paragraph_format.space_after = Pt(18)
cover_rows = [
    ("Sinh viên thực hiện", "[Họ và tên]"),
    ("Mã số sinh viên", "[Mã số sinh viên]"),
    ("Lớp", "[Lớp / nhóm học phần]"),
    ("Giảng viên hướng dẫn", "[Họ tên giảng viên]"),
]
cover_table = doc.add_table(rows=0, cols=2)
cover_table.autofit = False
for label, value in cover_rows:
    cells = cover_table.add_row().cells
    cells[0].width = Inches(2.25)
    cells[1].width = Inches(3.55)
    cells[0].text = label
    cells[1].text = value
    for idx, cell in enumerate(cells):
        set_cell_margins(cell, top=80, bottom=80)
        for pp in cell.paragraphs:
            pp.paragraph_format.space_after = Pt(0)
            for rr in pp.runs:
                rr.font.name = "Times New Roman"
                rr.font.size = Pt(11.5)
                rr.font.color.rgb = RGBColor.from_string(NAVY if idx == 0 else GRAY)
                rr.bold = idx == 0

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(55)
r = p.add_run("[Địa danh], tháng 12 năm 2026")
r.font.size = Pt(12)
r.font.color.rgb = RGBColor.from_string(GRAY)

doc.add_page_break()

# Abstract
doc.add_heading("Tóm tắt", level=1)
para(
    "Đồ án xây dựng một ứng dụng web cho phép người dùng tìm địa điểm, xem điều kiện thời tiết hiện tại và dự báo bảy ngày, đồng thời tham khảo ước tính nhiệt độ cao nhất của ngày kế tiếp từ mô hình học máy. Dữ liệu lịch sử được thu thập qua Open-Meteo Historical Weather API cho 20 thành phố thuộc nhiều vùng khí hậu. Sau khi tạo nhãn nhiệt độ cao ngày kế tiếp và làm sạch, bộ dữ liệu còn 65.100 mẫu. Nhóm sử dụng Random Forest Regressor, mã hóa mã thời tiết bằng One-Hot Encoding và biểu diễn mùa bằng hai biến sin/cos. Các cấu hình được so sánh trên tập validation năm 2024; cấu hình tốt nhất được huấn luyện lại trên dữ liệu trước năm 2025 rồi đánh giá trên tập test theo thời gian. Trên 13.980 mẫu test, mô hình đạt MAE 1,74°C, RMSE 2,45°C và R² 0,918. Ứng dụng được xây dựng bằng Streamlit, lấy dữ liệu dự báo trực tiếp theo tọa độ và lưu lịch sử tra cứu trên thiết bị chạy ứng dụng."
)
para("Từ khóa: dự báo thời tiết, hồi quy, Random Forest, Open-Meteo, Streamlit.", bold_prefix="Từ khóa:")

doc.add_heading("Thông tin thuật ngữ", level=2)
add_table(
    ["Thuật ngữ", "Ý nghĩa trong đồ án"],
    [
        ("ERA5", "Một bộ dữ liệu tái phân tích lịch sử; script của đồ án không cố định riêng ERA5."),
        ("Đặc trưng (feature)", "Biến đầu vào mà mô hình dùng để ước tính nhiệt độ."),
        ("Nhãn (target)", "Nhiệt độ cao nhất của ngày kế tiếp cần dự đoán."),
        ("MAE / RMSE", "Hai thước đo sai số hồi quy; đơn vị trong đồ án là °C."),
        ("R²", "Hệ số xác định đo mức độ mô hình giải thích biến thiên của nhãn; không phải accuracy."),
    ],
    widths=[1.55, 4.65],
    font_size=10.5,
)

# 1. Introduction
doc.add_heading("1. Mở đầu", level=1)
doc.add_heading("1.1. Lý do chọn đề tài", level=2)
para(
    "Thời tiết ảnh hưởng trực tiếp đến việc đi lại, học tập và sinh hoạt. Các dịch vụ dự báo hiện đại cung cấp dữ liệu theo tọa độ, nhưng một ứng dụng học máy nhỏ giúp người học thực hành trọn quy trình từ thu thập dữ liệu, tiền xử lý, huấn luyện đến triển khai. Vì vậy, đồ án chọn bài toán ước tính nhiệt độ cao nhất ngày kế tiếp và đặt mô hình trong một ứng dụng tra cứu thời tiết có thể chạy được."
)
doc.add_heading("1.2. Mục tiêu", level=2)
for item in [
    "Thu thập dữ liệu thời tiết lịch sử cho nhiều thành phố, tạo nhãn nhiệt độ cao nhất ngày kế tiếp.",
    "Khám phá, làm sạch và biểu diễn dữ liệu phù hợp với mô hình hồi quy.",
    "So sánh một số cấu hình Random Forest bằng validation và đánh giá trên tập test theo thời gian.",
    "Xây dựng ứng dụng có tìm kiếm địa điểm, hiển thị dự báo nhiều ngày, ước tính học máy và lịch sử tra cứu.",
]:
    bullet(item)
doc.add_heading("1.3. Phạm vi", level=2)
para(
    "Mô hình được huấn luyện trên dữ liệu của 20 thành phố, từ ngày 01/01/2018 đến 29/11/2026 trong bản dữ liệu hiện có. Mô hình dự đoán một đại lượng liên tục là nhiệt độ cao nhất ngày tiếp theo. Phần dự báo thời tiết bảy ngày trong ứng dụng được lấy trực tiếp từ Open-Meteo; kết quả học máy được hiển thị riêng để đối chiếu. Đồ án không xây dựng hệ thống quan trắc tại trạm, không dự báo thiên tai và không thay thế nguồn cảnh báo chính thức."
)

# 2. Theory
doc.add_heading("2. Cơ sở lý thuyết", level=1)
doc.add_heading("2.1. Bài toán hồi quy", level=2)
para(
    "Hồi quy là bài toán dự đoán một giá trị số từ các biến đầu vào. Trong đồ án, mỗi mẫu tương ứng với một ngày tại một thành phố. Đầu vào là điều kiện khí tượng và vị trí trong ngày t; nhãn là nhiệt độ cao nhất trong ngày t+1. Do nhãn có đơn vị °C và có thể nhận nhiều giá trị thực, các thước đo phù hợp gồm MAE, RMSE và R² thay vì accuracy của bài toán phân loại."
)
doc.add_heading("2.2. Random Forest Regressor", level=2)
p = para(
    "Random Forest là mô hình tổ hợp nhiều cây quyết định. Khi huấn luyện, mỗi cây được xây dựng trên mẫu bootstrap và xem xét một tập đặc trưng ngẫu nhiên tại các nút. Khi dự đoán hồi quy, kết quả của các cây được lấy trung bình. Việc kết hợp nhiều cây giúp mô hình học các quan hệ phi tuyến và giảm phụ thuộc vào một cây riêng lẻ."
)
marker(p, "FN4")
para(
    "Trong cấu hình cuối của đồ án, mô hình sử dụng 200 cây, độ sâu tối đa 22, tối thiểu 5 mẫu ở mỗi lá và xét 80% đặc trưng khi tìm điểm chia. `random_state=42` giúp kết quả có thể tái lập; `n_jobs=-1` cho phép tận dụng các lõi xử lý sẵn có."
)
doc.add_heading("2.3. Thước đo đánh giá", level=2)
add_table(
    ["Chỉ số", "Cách hiểu", "Hướng tốt hơn"],
    [
        ("MAE", "Trung bình độ lớn sai khác tuyệt đối giữa dự đoán và thực tế. Dễ diễn giải theo °C.", "Càng nhỏ càng tốt"),
        ("RMSE", "Căn bậc hai của sai số bình phương trung bình; phạt sai số lớn mạnh hơn MAE.", "Càng nhỏ càng tốt"),
        ("R²", "So sánh sai số của mô hình với biến thiên quanh giá trị trung bình của nhãn.", "Gần 1 thường tốt hơn; có thể âm"),
    ],
    widths=[.75, 4.65, .8],
    font_size=10,
)
p = para(
    "Các định nghĩa MAE, RMSE và R² được dùng theo tài liệu scikit-learn. R² = 0,918 không có nghĩa là mô hình dự đoán đúng 91,8% mẫu; chỉ số này mô tả mức độ giải thích biến thiên trên tập đánh giá."
)
marker(p, "FN5")

# 3. Requirements/design
doc.add_heading("3. Phân tích yêu cầu và thiết kế hệ thống", level=1)
doc.add_heading("3.1. Yêu cầu chức năng", level=2)
add_table(
    ["Mã", "Yêu cầu", "Kết quả thể hiện"],
    [
        ("F1", "Tìm địa điểm theo tên", "Danh sách kết quả gồm thành phố, khu vực và quốc gia."),
        ("F2", "Lấy dự báo khí tượng", "Hiển thị điều kiện hiện tại, nhiệt độ, độ ẩm, gió, mưa và 7 ngày."),
        ("F3", "Ước tính ngày kế tiếp", "Hiển thị dự đoán nhiệt độ cao nhất từ Random Forest cạnh dự báo API."),
        ("F4", "Xem lịch sử tra cứu", "Lưu các lần tra cứu theo ngày trên máy chạy ứng dụng; hỗ trợ tải CSV và xóa."),
    ],
    widths=[.45, 2.15, 3.6],
    font_size=10,
)
doc.add_heading("3.2. Luồng xử lý", level=2)
para("Người dùng nhập địa điểm → Geocoding API trả về tọa độ → Forecast API nhận vĩ độ, kinh độ và múi giờ → giao diện hiển thị thời tiết → pipeline Random Forest tạo ước tính nhiệt độ cao ngày mai → ứng dụng lưu lịch sử tra cứu.")
p = para(
    "Geocoding API của Open-Meteo chuyển tên địa điểm thành tọa độ địa lý. Ứng dụng truyền tọa độ đã chọn tới Forecast API để nhận dữ liệu hiện tại và các biến ngày."
)
marker(p, "FN2")
marker(p, "FN3")
doc.add_heading("3.3. Thành phần phần mềm", level=2)
add_table(
    ["Tệp / thành phần", "Vai trò"],
    [
        ("prepare_weather_data.py", "Gọi Archive API, ghép dữ liệu nhiều thành phố và tạo cột nhãn ngày kế tiếp."),
        ("train_weather_model.py", "Tiền xử lý, phân tích dữ liệu, so sánh cấu hình, đánh giá và lưu model/metrics/biểu đồ."),
        ("weather_ml.py", "Nạp pipeline đã lưu và tạo một dòng đặc trưng đúng thứ tự cho suy luận."),
        ("app.py", "Ứng dụng Streamlit: giao diện, gọi API thời tiết, dự đoán và quản lý lịch sử."),
        ("data/", "Bộ dữ liệu lịch sử CSV và lịch sử tra cứu JSON được tạo khi người dùng xem dự báo."),
        ("models/ và reports/", "Pipeline đã huấn luyện, chỉ số đánh giá và hình phân tích."),
    ],
    widths=[2.0, 4.2],
    font_size=10,
)

# 4. Dataset
doc.add_heading("4. Thu thập và tiền xử lý dữ liệu", level=1)
doc.add_heading("4.1. Nguồn dữ liệu", level=2)
p = para(
    "Script `prepare_weather_data.py` sử dụng Open-Meteo Historical Weather API (Archive API) để lấy dữ liệu ngày từ năm 2018. Script không truyền tham số `models`, nên dùng lựa chọn mặc định của API. Tài liệu hiện hành mô tả Best Match là lựa chọn có thể kết hợp IFS, ERA5 và ERA5-Land. Tệp CSV không lưu model nguồn cho từng dòng, vì vậy không thể xác định chính xác model nào tạo ra từng giá trị chỉ từ các tệp của project. Trong báo cáo, dữ liệu được gọi chung là dữ liệu lịch sử dạng lưới từ API, không phải phép đo trực tiếp tại từng trạm khí tượng."
)
marker(p, "FN1")
para(
    f"Bản dữ liệu hiện có gồm {METRICS['dataset']['source_rows']:,} dòng thô và {METRICS['dataset']['cities']} thành phố, từ {METRICS['dataset']['date_start']} đến {METRICS['dataset']['date_end']}. Sau tiền xử lý còn {METRICS['dataset']['rows_after_preprocessing']:,} mẫu hợp lệ."
)
cities = METRICS["trained_cities"]
countries = {
    "Bangkok": "Thái Lan", "Cape Town": "Nam Phi", "Da Nang": "Việt Nam", "Delhi": "Ấn Độ",
    "Dubai": "UAE", "Hanoi": "Việt Nam", "Ho Chi Minh City": "Việt Nam", "London": "Vương quốc Anh",
    "Los Angeles": "Hoa Kỳ", "Manila": "Philippines", "Melbourne": "Úc", "Mexico City": "Mexico",
    "Nairobi": "Kenya", "New York": "Hoa Kỳ", "Paris": "Pháp", "Sao Paulo": "Brazil",
    "Singapore": "Singapore", "Sydney": "Úc", "Tokyo": "Nhật Bản", "Toronto": "Canada",
}
add_table(
    ["Thành phố", "Quốc gia / vùng lãnh thổ"],
    [(city, countries.get(city, "—")) for city in cities],
    widths=[2.3, 3.9],
    font_size=10,
)
para(
    "Các thành phố được chọn để có đại diện ở nhiều vùng khí hậu. Tập huấn luyện hiện tại vẫn chỉ bao phủ 20 thành phố; việc ứng dụng tìm được một địa điểm khác không đồng nghĩa model đã được kiểm chứng tại địa điểm đó."
)
doc.add_heading("4.2. Đặc trưng và nhãn", level=2)
add_table(
    ["Nhóm", "Biến", "Diễn giải"],
    [
        ("Đầu vào số", "temperature_2m_max, temperature_2m_min", "Nhiệt độ cao nhất và thấp nhất ngày hiện tại (°C)."),
        ("Đầu vào số", "precipitation_sum", "Tổng lượng mưa ngày hiện tại (mm)."),
        ("Đầu vào phân loại", "weather_code", "Mã thời tiết WMO, được One-Hot Encoding."),
        ("Đầu vào số", "wind_speed_10m_max", "Tốc độ gió tối đa ở độ cao 10 m (km/h)."),
        ("Vị trí", "latitude, longitude", "Vĩ độ và kinh độ của thành phố."),
        ("Mùa", "day_sin, day_cos", "Ngày trong năm được mã hóa tuần hoàn bằng sin/cos."),
        ("Nhãn", "target_temperature_2m_max", "Nhiệt độ cao nhất của ngày kế tiếp (°C)."),
    ],
    widths=[1.1, 2.65, 2.45],
    font_size=9.5,
)
doc.add_heading("4.3. Các bước tiền xử lý", level=2)
for item in [
    "Đọc CSV, chuyển cột ngày về kiểu ngày và sắp xếp từng chuỗi theo thành phố, ngày.",
    "Chuyển các cột số về kiểu số; giá trị không chuyển đổi được trở thành thiếu.",
    "Loại mẫu thiếu giá trị đầu vào hoặc nhãn. Do nhãn được tạo bằng cách lấy nhiệt độ ngày kế tiếp, ngày cuối của mỗi chuỗi không có nhãn; 20 dòng cuối bị loại.",
    "Đổi mã WMO thành biến phân loại và mã hóa One-Hot Encoding; mã chưa gặp khi huấn luyện được bỏ qua an toàn.",
    "Biểu diễn chu kỳ năm bằng sin và cos để hai thời điểm cuối và đầu năm không bị xem là cách xa nhau.",
    "Không chuẩn hóa biến số vì Random Forest phân chia theo ngưỡng; pipeline lưu bước mã hóa cùng mô hình để dùng thống nhất khi suy luận.",
]:
    bullet(item)
para(
    "Cặp biến mùa được tính theo góc θ = 2π × ngày_trong_năm / 365,25; sau đó tạo day_sin = sin(θ) và day_cos = cos(θ). Cách biểu diễn này giữ tính tuần hoàn của lịch năm."
)
figure("weather_data_overview.png", "Hình 1. Phân bố nhiệt độ cao ngày kế tiếp và trung bình theo thành phố. Nguồn: kết quả EDA của đồ án.", width=6.05)
figure("weather_feature_correlation.png", "Hình 2. Tương quan Pearson giữa các biến số và nhãn. Hệ số tương quan mô tả quan hệ tuyến tính từng cặp, không phải mức độ nhân quả.", width=4.9)

# 5. Modeling
doc.add_page_break()
doc.add_heading("5. Xây dựng và huấn luyện mô hình", level=1)
doc.add_heading("5.1. Chia tập dữ liệu", level=2)
para(
    "Đồ án chia dữ liệu theo ngày của nhãn target_date thay vì chia ngẫu nhiên. Cách này mô phỏng việc dự đoán tương lai và tránh để các ngày của cùng giai đoạn xuất hiện lẫn lộn giữa train và test. Tập train gồm nhãn trước 01/01/2024; validation gồm năm 2024; test gồm nhãn từ 01/01/2025 đến 30/11/2026."
)
add_table(
    ["Tập", "Khoảng target_date", "Số mẫu", "Mục đích"],
    [
        ("Train ban đầu", "Trước 2024-01-01", f"{METRICS['splits']['train_samples']:,}", "Huấn luyện các cấu hình thử nghiệm."),
        ("Validation", "2024-01-01 đến 2024-12-31", f"{METRICS['splits']['validation_samples']:,}", "Chọn cấu hình theo MAE."),
        ("Test", f"{METRICS['test']['start']} đến {METRICS['test']['end']}", f"{METRICS['splits']['test_samples']:,}", "Đánh giá cuối sau khi chọn cấu hình."),
    ],
    widths=[1.05, 2.05, .8, 2.3],
    font_size=9.5,
)
para(
    f"Sau khi chọn cấu hình, pipeline cuối được huấn luyện lại trên toàn bộ dữ liệu có target_date trước năm 2025 ({METRICS['splits']['train_samples'] + METRICS['splits']['validation_samples']:,} mẫu). Tập test gồm {METRICS['test']['samples']:,} mẫu và không được dùng để chọn siêu tham số."
)
doc.add_heading("5.2. Tinh chỉnh siêu tham số", level=2)
candidate_rows = []
for candidate in METRICS["tuning_candidates"]:
    depth = candidate["max_depth"] if candidate["max_depth"] is not None else "Không giới hạn"
    candidate_rows.append((
        f"{candidate['n_estimators']} cây",
        str(candidate["min_samples_leaf"]),
        f"{candidate['max_features']:.2f}",
        str(depth),
        f"{candidate['validation_mae_c']:.3f} °C",
    ))
add_table(
    ["Số cây", "Mẫu tối thiểu / lá", "Tỷ lệ đặc trưng", "Độ sâu tối đa", "Validation MAE"],
    candidate_rows,
    widths=[.75, 1.1, 1.05, 1.15, 1.75],
    font_size=9.5,
)
para(
    f"Cấu hình có MAE thấp nhất trên validation là {METRICS['best_hyperparameters']['n_estimators']} cây, min_samples_leaf = {METRICS['best_hyperparameters']['min_samples_leaf']}, max_features = {METRICS['best_hyperparameters']['max_features']}, max_depth = {METRICS['best_hyperparameters']['max_depth']}; MAE validation đạt {METRICS['validation']['best_mae_c']:.3f}°C."
)

# 6. App
doc.add_heading("6. Ứng dụng minh họa", level=1)
doc.add_heading("6.1. Công nghệ", level=2)
add_table(
    ["Công nghệ", "Cách sử dụng"],
    [
        ("Python", "Ngôn ngữ triển khai thu thập dữ liệu, huấn luyện và ứng dụng."),
        ("Pandas và NumPy", "Đọc, làm sạch, biến đổi và tính toán dữ liệu."),
        ("scikit-learn", "Pipeline tiền xử lý, OneHotEncoder, RandomForestRegressor và thước đo."),
        ("Streamlit", "Tạo giao diện web tương tác; CSS bổ sung bố cục responsive và hiệu ứng."),
        ("Requests / Open-Meteo", "Gọi dịch vụ tìm địa điểm và dự báo khí tượng trực tiếp."),
        ("Joblib", "Lưu và nạp pipeline đã huấn luyện."),
    ],
    widths=[1.65, 4.55],
    font_size=10,
)
doc.add_heading("6.2. Các trang và chức năng", level=2)
for item in [
    "Tổng quan: giới thiệu luồng địa điểm → dữ liệu khí tượng → dự báo và lối tắt tới trang dự báo.",
    "Dự báo thời tiết: tìm và chọn địa điểm; xem điều kiện hiện tại, độ ẩm, gió, khả năng mưa, nhiệt độ cao/thấp và dự báo 6 ngày tiếp theo.",
    "Ước tính học máy: nạp pipeline đã lưu để ước tính nhiệt độ cao ngày mai; hiển thị song song dự báo ngày mai từ Open-Meteo và các chỉ số test để tham khảo.",
    "Lịch sử dự báo: lưu tối đa một bản ghi cho mỗi địa điểm trong một ngày trên máy chạy ứng dụng; cho phép tải CSV hoặc xóa dữ liệu.",
]:
    bullet(item)
para(
    "Trang dự báo gọi Geocoding API để lấy tên địa điểm, tọa độ và múi giờ. Forecast API nhận tọa độ cùng các biến current/daily. Đồ án yêu cầu kết nối Internet để tra cứu; nếu API không truy cập được, ứng dụng hiển thị thông báo và không có dữ liệu trực tiếp mới."
)
doc.add_heading("6.3. Chạy ứng dụng", level=2)
for command in [
    "python -m venv .venv",
    ".\\.venv\\Scripts\\Activate.ps1",
    "pip install -r requirements.txt",
    "streamlit run app.py",
]:
    p = para(command)
    p.paragraph_format.left_indent = Cm(.65)
    p.paragraph_format.space_after = Pt(2)
    for run in p.runs:
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        run.font.size = Pt(10)

# 7. Results
doc.add_heading("7. Thực nghiệm và đánh giá", level=1)
doc.add_heading("7.1. Kết quả trên tập test", level=2)
test = METRICS["test"]
results_rows = [
    ("Random Forest", f"{test['mae_c']:.2f} °C", f"{test['rmse_c']:.2f} °C", f"{test['r2']:.3f}"),
    ("Persistence: nhiệt độ cao ngày mai bằng hôm nay", f"{test['persistence_mae_c']:.2f} °C", "—", "—"),
    ("Baseline trung bình tập train", f"{test['mean_baseline_mae_c']:.2f} °C", "—", "—"),
]
add_table(
    ["Phương pháp", "MAE", "RMSE", "R²"],
    results_rows,
    widths=[3.05, 1.0, 1.0, 1.15],
    font_size=10,
)
para(
    f"Trên {test['samples']:,} mẫu test từ {test['start']} đến {test['end']}, mô hình đạt MAE {test['mae_c']:.2f}°C và RMSE {test['rmse_c']:.2f}°C. So với baseline persistence có MAE {test['persistence_mae_c']:.2f}°C, MAE của Random Forest thấp hơn khoảng {(1-test['mae_c']/test['persistence_mae_c'])*100:.1f}%. Đây là mức cải thiện trong lần đánh giá hiện tại, không phải bảo đảm sai số cho dự báo tương lai."
)
para(
    "R² = 0,918 cho thấy mô hình giải thích được phần lớn biến thiên của nhãn trong tập test. Đây không phải accuracy 91,8%; bài toán là hồi quy và không có nhãn đúng/sai theo lớp. MAE cho biết độ lệch tuyệt đối trung bình, còn RMSE nhạy hơn với những trường hợp dự đoán lệch lớn."
)
figure("weather_feature_importance.png", "Hình 3. Mức độ quan trọng của 12 đặc trưng đứng đầu trong Random Forest. Đây là độ quan trọng nội tại của mô hình, không chứng minh quan hệ nhân quả.", width=5.85)
figure("weather_test_predictions.png", "Hình 4. Nhiệt độ cao thực tế và giá trị mô hình dự đoán trên tập test; đường đứt là vị trí dự đoán trùng hoàn toàn với thực tế.", width=4.8)
doc.add_heading("7.2. Nhận xét", level=2)
for item in [
    "Baseline persistence đã khá mạnh vì nhiệt độ cao của hai ngày liền nhau thường có liên hệ. Random Forest vẫn cải thiện MAE khoảng 8,4% so với baseline này trong tập test.",
    "Đặc trưng nhiệt độ cao ngày hiện tại có mức quan trọng lớn nhất; điều này phù hợp với tương quan cao giữa nhiệt độ ngày hiện tại và nhiệt độ cao ngày kế tiếp.",
    "Các điểm dự đoán tập trung quanh đường chéo trên biểu đồ, nhưng vẫn có độ phân tán và một số sai số lớn hơn ở vùng nhiệt độ thấp hoặc cao.",
    "Kết quả test chỉ đo các ngày mới hơn tại những thành phố đã có trong train. Kết quả chưa đánh giá khả năng tổng quát hóa sang thành phố hoàn toàn mới.",
]:
    bullet(item)

# 8. Limitations / conclusion
doc.add_heading("8. Hạn chế và hướng phát triển", level=1)
doc.add_heading("8.1. Hạn chế", level=2)
for item in [
    "Phạm vi dữ liệu là 20 thành phố. Geocoding và Forecast API có thể trả dự báo cho địa điểm khác, nhưng kết quả học máy tại thành phố ngoài tập huấn luyện là ngoại suy và cần xem thận trọng.",
    "Tập lịch sử lấy từ Archive API mà không cố định model nguồn, còn khi chạy ứng dụng đầu vào đến từ Forecast API. Hai nguồn và cách tạo dữ liệu không hoàn toàn giống nhau, nên sai số triển khai có thể khác MAE test.",
    "Tập test chia theo thời gian nhưng không giữ riêng một số thành phố. Vì vậy MAE/RMSE hiện tại không chứng minh độ chính xác không gian tại địa điểm chưa thấy.",
    "Ứng dụng phụ thuộc vào Internet và dịch vụ Open-Meteo. Dữ liệu có thể thay đổi hoặc tạm thời không truy cập được; trang ứng dụng nêu nguồn dữ liệu để người xem đối chiếu.",
]:
    bullet(item)
doc.add_heading("8.2. Hướng phát triển", level=2)
for item in [
    "Bổ sung các thành phố ở Việt Nam, gồm Cao Lãnh và các khu vực lân cận; đánh giá thêm bằng chiến lược leave-one-city-out.",
    "So sánh Random Forest với các mô hình hồi quy khác trên cùng cách chia dữ liệu, cùng baseline và cùng tập test.",
    "Bổ sung kiểm tra drift dữ liệu, sai số theo mùa và sai số theo nhóm khí hậu; cập nhật dữ liệu định kỳ có kiểm soát.",
    "Lưu thời điểm, nguồn và trạng thái API rõ ràng hơn; thêm kiểm tra dữ liệu đầu vào và hỗ trợ thông báo khi model chưa có.",
]:
    bullet(item)
doc.add_heading("9. Kết luận", level=1)
conclusion_paragraph = para(
    "Đồ án đã xây dựng được một quy trình học máy có thể chạy từ dữ liệu lịch sử đến ứng dụng: tải dữ liệu 20 thành phố, tạo nhãn ngày kế tiếp, làm sạch 65.100 mẫu, chọn cấu hình Random Forest trên validation và đánh giá theo thời gian trên 13.980 mẫu test. Model đạt MAE 1,74°C, RMSE 2,45°C và R² 0,918, đồng thời giảm MAE khoảng 8,4% so với baseline persistence trong lần chạy hiện tại. Ứng dụng Streamlit cho phép chọn địa điểm, xem dự báo khí tượng bảy ngày, tham khảo dự đoán nhiệt độ ngày mai và tra cứu lịch sử. Kết quả đáp ứng mục tiêu minh họa ứng dụng học máy, nhưng chưa chứng minh khả năng tổng quát hóa sang thành phố chưa xuất hiện trong dữ liệu huấn luyện."
)
conclusion_paragraph.paragraph_format.keep_together = True

# References
doc.add_heading("Tài liệu tham khảo", level=1)
refs = [
    ("Open-Meteo. “Historical Weather API.” Tài liệu về dữ liệu lịch sử và biến thời tiết ngày. Truy cập ngày 06/12/2026. ", "Historical Weather API", "https://open-meteo.com/en/docs/historical-weather-api"),
    ("Open-Meteo. “Geocoding API.” Tài liệu tìm địa điểm và trả về tọa độ. Truy cập ngày 06/12/2026. ", "Geocoding API", "https://open-meteo.com/en/docs/geocoding-api"),
    ("Open-Meteo. “Weather Forecast API.” Tài liệu API dự báo theo tọa độ. Truy cập ngày 06/12/2026. ", "Weather Forecast API", "https://open-meteo.com/en/docs"),
    ("scikit-learn Developers. “RandomForestRegressor.” Tài liệu scikit-learn 1.9.1. Truy cập ngày 06/12/2026. ", "RandomForestRegressor", "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html"),
    ("scikit-learn Developers. “Regression Metrics.” Tài liệu về MAE, RMSE và R². Truy cập ngày 06/12/2026. ", "Regression Metrics", "https://scikit-learn.org/stable/api/sklearn.metrics.html"),
    ("Open-Meteo. “Licence.” Điều kiện ghi nguồn dữ liệu theo CC BY 4.0. Truy cập ngày 06/12/2026. ", "Licence", "https://open-meteo.com/en/license"),
]
for prefix, title, url in refs:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.left_indent = Cm(.65)
    p.paragraph_format.first_line_indent = Cm(-.45)
    p.add_run(prefix)
    add_hyperlink(p, title, url)
    p.add_run(".")

doc.add_heading("Phụ lục A. Lệnh tái tạo dữ liệu và mô hình", level=1)
para("Chạy trong thư mục gốc của project, sau khi cài các gói trong requirements.txt:")
for command in ["python prepare_weather_data.py", "python train_weather_model.py", "streamlit run app.py"]:
    p = para(command)
    p.paragraph_format.left_indent = Cm(.65)
    p.paragraph_format.space_after = Pt(2)
    for run in p.runs:
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        run.font.size = Pt(10)

doc.add_heading("Phụ lục B. Ghi nguồn dữ liệu", level=1)
p = para(
    "Khi trình bày hoặc chia sẻ ứng dụng, cần ghi rõ dữ liệu và dự báo được cung cấp bởi Open-Meteo, kèm liên kết tới trang nguồn và giấy phép CC BY 4.0. Cần xem lại điều khoản sử dụng nếu mục đích triển khai thay đổi."
)
marker(p, "FN6")

doc.core_properties.title = "Báo cáo đồ án: Ứng dụng dự báo thời tiết kết hợp học máy"
doc.core_properties.subject = "Random Forest Regressor dự đoán nhiệt độ cao nhất ngày kế tiếp"
doc.core_properties.author = "[Họ và tên sinh viên]"
doc.core_properties.keywords = "dự báo thời tiết, machine learning, Random Forest, Open-Meteo"
doc.save(OUT)
print(OUT)
