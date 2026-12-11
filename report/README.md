# Bản thảo tiếng Anh cho Journal of Intelligent Information Systems (Springer)

Template: Springer Nature LaTeX template, bản tháng 12/2024 (`sn-jnl.cls`, style `sn-basic` đánh số, đúng yêu cầu JIIS), tải từ trang LaTeX author support mà trang hướng dẫn nộp bài của JIIS trỏ tới.
Thư mục phẳng, không có thư mục con (JIIS yêu cầu vậy khi nộp mã nguồn LaTeX).

## Biên dịch

```bash
cd report
python scripts/make_journal_stats.py    # kiểm định ghép cặp -> generated/journal_stats.json (~1 phút)
python scripts/make_journal_tables.py   # bảng + macro số liệu -> report/*.tex
pdflatex Fig1.tex && pdftops -eps Fig1.pdf Fig1.eps   # hình 1, chữ Helvetica
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex   # hoặc: latexmk -pdf main.tex
python scripts/flatten_journal.py       # gói nộp bài -> report/submission/ (1 file .tex phẳng)
```

Không sửa tay `numbers.tex` và `tab_*.tex`. Mọi số trong bài lấy từ các file này, trừ các số ghi ở sổ bằng chứng bên dưới.

## Sổ bằng chứng (tóm tắt)

Điều kiện chung: tập ngoài dev (LiHua-World 435 câu, MultiHop-RAG 2.156 câu), cùng chỉ mục, ngân sách 4.000 token và giám khảo trong từng cột, 3 lượt sinh.
Kiểm định: bootstrap ghép cặp 10.000 lần và hoán vị đổi dấu 10.000 lần trên điểm từng câu (trung bình 3 lượt), Holm trên 4 thiết lập.
Các kiểm định gộp này được làm sau khi có kết quả, nên mức cao nhất là A-kp.

| Khẳng định | Số | Mức | Cách viết trong bài |
|---|---|---|---|
| MiniRAG-ES hơn MiniRAG tái lập (C0→SET) | +7,07 đến +13,13 pp, mọi KTC > 0, p_H < 0,001 | A-kp | "improves … (all Holm-adjusted p < 0.001)" |
| ST (C1) | +1,00 đến +5,72 pp, p_H ≤ 0,004 cả 4 thiết lập | A-kp | "improves accuracy in all four settings" |
| F (C2) | 3/4 thiết lập có ý nghĩa; LiHua/Qwen +3,09 [−0,31; 6,49] | A-kp / C | "not confirmed there" cho LiHua/Qwen |
| CE | không thiết lập nào có ý nghĩa sau Holm | D | "cannot attribute a gain to the cross-encoder" |
| SET (C3) | chỉ MHR/Phi +2,83 [1,67; 3,99]; còn lại không phân biệt được | A-kp / D | "depends on the generator and the dataset" |
| Số bài MiniRAG gốc (BM25, RAPTOR, HippoRAGv2, GraphRAG, LightRAG, MiniRAG) | Bảng 1 bản ACL 2026 (2026.acl-long.1721, tr. 37126), giám khảo GPT-4o; đã đối chiếu tự động 24 ô với PDF | G | khối (a) bảng 1, in nghiêng, không tô đậm, không tính hiệu số |
| 93,7% / 47,3% đoạn chứa đáp án | dev LiHua, Qwen (chẩn đoán) | chẩn đoán | nêu là chẩn đoán trên câu dev |
| Bằng chứng trong nguồn, token, theo loại câu, độ ổn định và kiểm tra chéo giám khảo | `generated/selection_evidence.tex`, `selection_by_type.tex`, `judge_agreement.tex`, `cross_judge.tex`; số Phi lấy từ `sections/full_mhr.tex` | mô tả | không kiểm định |

## Còn phải bổ sung trước khi nộp

- Họ tên, email, ORCID, đơn vị của tác giả (`[CHECK]` trong `main.tex`), lời cảm ơn, tài trợ, đóng góp từng tác giả.
- Tuyên bố có dùng AI hỗ trợ soạn bài (JIIS yêu cầu khai trong Methods hoặc mục tương đương).
- JIIS muốn hình ở dạng EPS/TIFF: hình 1 đang vẽ bằng TikZ trong `fig_overview.tex`, nếu ban biên tập yêu cầu thì xuất ra `Fig1.eps`.
- Chưa có đối chứng NaiveRAG/BM25/RRF ở mức trả lời câu hỏi theo cùng giao thức (đã ghi ở mục 4.6).
