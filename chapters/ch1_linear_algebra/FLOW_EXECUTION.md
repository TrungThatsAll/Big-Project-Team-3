# Biên bản Flow 9 bước – Chapter 1 (bản cập nhật)

Áp dụng sơ đồ và quy tắc nhóm cung cấp, không thay thế flow chung.

| Bước / cổng | Bằng chứng hiện có | Trạng thái |
|---|---|---|
| 1. Spec | spec.md, phạm vi, biên, bổ sung quy ước scale | Có tài liệu |
| 2. Oracle | spec.md, 100 ca độc lập + regression trước sửa | Có tài liệu và bằng chứng regression; trình tự của phiên đầu không xác nhận |
| Gate 1 | Đặc tả + oracle | Cần người học duyệt |
| 3. Prompt | prompts.md (mẫu), PROMPT_LOG.md (thực tế) | Có log hiện tại; thiếu log nguyên văn phiên ban đầu |
| 4. Sinh mã | Giữ source gốc, sửa từng hàm ảnh hưởng, refactor docstring | Có bản sửa cục bộ; không giả nhận lịch sử commit nhỏ |
| 5. Đọc hiểu | analysis.md, câu hỏi phản biện | Tài liệu hỗ trợ, cần tự giải thích |
| Gate 2 | Tự giải thích bằng lời của mình | CHƯA xác nhận |
| 6. Test | TEST_RESULT.md, tests/ | 160 test pass cục bộ |
| 7. Debug và lặp | 6 fail trước sửa, oracle độc lập, sửa scale, regression pass | Có bằng chứng thực tế |
| Gate 3 | Bộ test định lượng 100% pass, sai số theo oracle | Đạt trong phạm vi test đã chạy; không đảm bảo mọi đầu vào |
| 8. Dọn mã | docstring, README, examples, benchmark | Bản cập nhật có |
| 9. Phản tư | PROMPT_LOG.md, analysis.md | Phần kỹ thuật có; phản tư cá nhân chưa xác nhận |

## Checklist 11 mục
1. Có spec; 2. Oracle độc lập có; 3. Không hàm cấm (kiểm tra AST); 4. Không mutate trên các ca test, source dùng bản sao; 5. Type hints, docstring có, rà soát PEP 8 thủ công, chưa chạy linter; 6. Biên và dung sai có, giới hạn ghi rõ; 7. 100 ca oracle cho 20 hàm công khai, mỗi hàm 2 chuẩn + 2 biên + 1 random; 8. Test so sánh atol=1e-8/rtol=1e-6 hoặc atol=0 cho det nhỏ; 9. Người học tự giải thích – chưa; 10. Log thực tế phiên này có, phiên trước cần bổ sung; 11. Commit bản mới – chưa (repo private). Một commit cập nhật duy nhất không đáp ứng hoàn toàn yêu cầu commit từng bước nhỏ, không được khai là đã thực hiện.

**Không xác nhận cả 3 gate đã vượt qua**: Gate 1 và Gate 2 cần chính thành viên phụ trách. Bản cục bộ đủ tài liệu và kết quả để review; không thay đổi repo nhóm.

## Bản V2
Giữ nguyên cấu trúc Chapter 1. Bổ sung `giai_thich_code.md` cho Bước 5, `CHECKLIST_CH1.md` cho nghiệm thu, log hồi quy trước/sau sửa trong `results/` cho Bước 7 và prompt thực tế cho Bước 9. Hai mô tả độ phức tạp được sửa trong docstring; thuật toán giữ nguyên. Bằng chứng test lần V2 nằm trong `results/pytest_output.txt`. Gate 1/Gate 2 vẫn chờ sinh viên xác nhận; không đánh dấu thay.
