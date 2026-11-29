# Đánh giá toàn bộ MultiHop-RAG qua ba seed sinh

Mỗi cấu hình C0, ST, F, CE và SET được tính điểm trên 2.556 câu cho từng SLM và từng seed sinh (101, 202, 303). Tập câu hỏi gồm 2.156 câu test nội bộ và 400 câu phát triển, với ID và phân chia đã khóa. Giữ riêng kết quả 2.156 câu test để diễn giải khả năng khái quát.

Giữ nguyên phán quyết test đã lưu cho từng seed. Trên 400 câu phát triển, dùng cùng ngữ cảnh đã khóa ở phép đánh giá seed 101 cho cả ba lượt sinh. F và CE dùng điểm ngoài fold. SET chọn tham số trong phần huấn luyện của fold ngoài. Vì ngữ cảnh phát triển được giữ cố định, biến thiên trên phần này phản ánh sinh đáp án và chấm đáp án trong thiết lập đó. Phi giữ cấu hình LongRoPE trong lượt đánh giá seed 101.

Dùng `gemini-3.5-flash-lite` với rubric Step 2 đã khóa. Prompt chấm gồm câu hỏi, đáp án chuẩn và đáp án mô hình. Judge chấm ba lượt và lấy nhãn đa số. Các cấu hình có cùng câu hỏi và đáp án giống hệt trong cùng một seed được dùng chung phán quyết. Giữ quy tắc thử lại và nhãn `unparsed` đã ghi trong giao thức SET.

Với từng seed và cấu hình, ACC và ERR là tỷ lệ nhãn đa số `accurate` và `error` trên toàn bộ 2.556 câu. Mẫu số bao gồm mọi câu, kể cả câu mang nhãn `no_majority` hoặc `unparsed`. Bảng báo cáo trung bình và độ lệch chuẩn mẫu qua ba seed sinh cho từng SLM. Dấu ± biểu thị độ lệch chuẩn mẫu.

Kết quả seed 101 giữ ở thư mục gốc của từng lượt chạy. Đầu vào đã băm, nhật ký sinh, ba lượt chấm và kết quả mới ở các thư mục `s202/` và `s303/`. Lệnh `aggregate` đọc lại phán quyết từng câu, kiểm tra đủ 2.556 ID ở mọi seed và ghi `results_three_seeds.json` cùng dấu vân tay của các đầu vào. Nhật ký phục vụ ghi model và phiên bản vLLM cho từng lượt bổ sung.

## Nhật ký thực thi

- Phi seed 202 và 303 đều có 1.566 phản hồi sinh hợp lệ. Hash prompt khớp với seed 101 cho đủ 1.566 yêu cầu mỗi seed. Các phản hồi xác nhận model `microsoft/Phi-3.5-mini-instruct` và giới hạn 1.024 token đầu ra. Lần lượt 283 và 284 phản hồi dừng ở giới hạn đó.
- Phi seed 303 được chạy tiếp sau hai lỗi API Modal. Nhật ký giữ lại các lỗi và các phản hồi sinh thành công theo từng yêu cầu.
