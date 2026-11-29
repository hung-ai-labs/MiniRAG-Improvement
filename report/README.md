# report/ — bản LaTeX của bài báo

Bản thảo hiện tại dùng `sections/full_mhr.tex` và `sections/selection_method.tex`.
Sổ bằng chứng của lượt chạy toàn bộ nằm ở `notes/full_mhr_evidence.md`.

Từ thư mục `MiniRAG-Improvement`, chạy các lệnh dưới đây bằng Python trong môi trường thí nghiệm.
Ngữ cảnh cho 400 câu đã được chuẩn bị bằng bước `prepare`. Hai bước trực tuyến cần biến môi trường
của Qwen và Gemini như các lần chạy trước. Chúng dùng lại journal khi tiếp tục sau gián đoạn.

```powershell
python -B -m reproduce.mhr_full answers
python -B -m reproduce.mhr_full judge
python -B -m reproduce.mhr_full report
```

Từ thư mục `report/`, chạy `python scripts/make_full_mhr_table.py` trước khi biên dịch.
Bảng toàn tập chỉ hiện điểm khi cả năm cấu hình đã có phán quyết trên 2.556 câu.
Bảng hai bộ dữ liệu dùng 2.156 câu ngoài tập phát triển của MultiHop-RAG. Phần còn lại gồm 400 câu phát triển được đánh giá ngoài fold ở seed 101 trong bảng toàn tập.
Chạy `python scripts/make_judge_agreement.py` để sinh bảng độ ổn định từ các phán quyết đã lưu.

Phân tích trước đây trên hai bộ dữ liệu nằm trong `sections/evidence_selection.tex`
và `sections/selection_analysis.tex`. Script `scripts/make_selection_tables.py` sinh các bảng
và biểu đồ từ các báo cáo theo seed.
Trong `full_mhr.tex`, `evidence_selection.tex` và `selection_analysis.tex`, giao thức chấm dùng `deepseek-flash` cho LiHua-World và `gemini-3.5-flash-lite` cho MultiHop-RAG, với ba lượt chấm mỗi câu trả lời. Các mục `03_setup.tex`, `06_results.tex` và `09_limitations.tex` thuộc thí nghiệm xếp hạng đoạn trước đây trên LiHua-World. Giao thức được ghi trong sổ bằng chứng của thí nghiệm đó dùng `gemini-flash-lite-latest` và chỉ lấy lượt chấm đầu của mỗi lượt sinh.
Để đối chiếu hai ví dụ, tra `mhr-0011` và `mhr-0016` trong `answers.jsonl` và
`judge_gemini35/per_question.csv` của CE_s101 và SET_s101. Quy tắc chọn là câu ngoài nhóm
Null đầu tiên theo thứ tự test cho mỗi chiều đổi nhãn đúng ở seed 101.

## Biên dịch

Cần MiKTeX (hoặc TeX Live) và Perl (latexmk cần Perl; Git for Windows đã có sẵn).

```powershell
cd report
latexmk main.tex        # XeLaTeX + BibTeX, PDF ra build/main.pdf
latexmk -c              # dọn file phụ
```

Trong VS Code: cài extension **LaTeX Workshop** (`James-Yu.latex-workshop`). Extension tự đọc `latexmkrc`, lưu file là biên dịch lại.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `main.tex` | Preamble (XeLaTeX, Times New Roman, tiếng Việt) và thứ tự các mục |
| `notation.tex` | Bảng ký hiệu dùng chung |
| `sections/` | Mỗi mục một file; dàn ý viết dưới dạng chú thích `%` |
| `generated/` | **Do script sinh**: `numbers.tex` (macro số liệu), `table_*.tex`. Không sửa tay |
| `figures/` | Hình (PDF/PNG), tự vẽ hoặc sinh từ script |
| `refs.bib` | Tài liệu tham khảo; xác minh từng mục trước khi nộp |
| `notes/so_bang_chung.md` | Sổ bằng chứng, bảng chuyển mã, thuật ngữ |

## Quy ước

- Không gõ tay số liệu vào `sections/`; dùng macro trong `generated/numbers.tex`.
- `\todo{...}` hiện chữ đỏ `[CẦN BỔ SUNG: ...]`; xoá hết trước khi nộp.
- Thứ tự viết: bảng chính → Thiết lập → Phương pháp → Kết quả → Phân tích → Thảo luận, Hạn chế → Công trình liên quan → Giới thiệu, Kết luận → Tóm tắt, tiêu đề.
