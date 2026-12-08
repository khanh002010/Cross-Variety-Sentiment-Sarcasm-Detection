# Tổng Hợp Phương Pháp EDA Từ Tài Liệu Tham Khảo & Hướng Dẫn Đồ Án DS102

Tài liệu này tổng hợp khung phân tích khám phá dữ liệu (EDA) được chắt lọc từ:
1. **Hướng dẫn thực hiện đồ án DS102** (`2026-HƯỚNG-DẪN-THỰC-HIỆN-ĐỒ-ÁN-MÔN-MÁY-HỌC-THỐNG-KÊ.docx`)
2. **Báo cáo mẫu Nhóm 25** (`[studocu.com] - Dự đoán Kết Quả Học Tập Sinh Viên...pdf`)
3. **12 bài báo khoa học trong thư mục `DS102/paper/`**

---

## 1. Yêu cầu EDA theo chuẩn môn DS102 & Báo cáo mẫu

Theo Hướng dẫn đồ án DS102 (Hướng 2: *Xây dựng hệ thống máy học với tập dữ liệu có sẵn*) và Báo cáo mẫu Nhóm 25, phần **Mục 2: Dữ liệu** cần đi theo trình tự chuẩn thống kê:

1. **Giới thiệu & Mô tả cấu trúc dữ liệu:** Nguồn gốc tập dữ liệu, số lượng mẫu ở các tập (`train`, `valid`), danh sách thuộc tính định tính (`categorical`) và định lượng (`numerical`), định nghĩa rõ biến mục tiêu.
2. **Kiểm tra chất lượng dữ liệu:** Kiểm tra giá trị thiếu (*missing values*), dòng trùng lặp (*duplicates*), rò rỉ dữ liệu giữa train–valid (*overlap*) và giá trị hiếm (*rare categories*).
3. **Phân tích đơn biến (Univariate Analysis):**
   - Biến định tính / biến mục tiêu: thống kê tần suất, phát hiện **mất cân bằng lớp** (*class imbalance*).
   - Biến định lượng: kiểm tra phân phối, độ lệch (*skewness*), ngoại lệ (*outliers*), và áp dụng phép biến đổi (`log1p`) nếu bị lệch phải mạnh để hỗ trợ các mô hình tuyến tính như Logistic Regression.
4. **Phân tích đa biến & Kiểm định giả thuyết thống kê (Multivariate & Statistical Tests):**
   - **Biến phân loại × Biến mục tiêu:** Dùng kiểm định **Chi-Square ($\chi^2$)** và **Cramér's V** để chứng minh mối liên hệ có ý nghĩa thống kê.
   - **Biến số × Biến mục tiêu:** Dùng kiểm định phi tham số (**Mann–Whitney U**) hoặc boxplot so sánh phân phối giữa 2 lớp.
   - **Kiểm tra đa cộng tuyến (Multicollinearity):** Dùng **Ma trận tương quan Pearson (Heatmap)** và chỉ số **VIF (Variance Inflation Factor < 5)** trước khi đưa các biến định lượng vào mô hình tuyến tính.
5. **Từ EDA sang Tiền xử lý (Preprocessing Pipeline):** Mọi bước xử lý (lọc trùng, biến đổi log, chuẩn hóa `StandardScaler`, xử lý mất cân bằng `class_weight`) phải được suy ra trực tiếp từ kết quả EDA.

---

## 2. Gợi ý EDA đặc thù cho bài toán Sentiment & Sarcasm trên `en-UK` từ 12 bài báo

| Bài báo tiêu biểu | Điểm cốt lõi cần khảo sát trong EDA |
| :--- | :--- |
| **Srirag et al. (ACL 2025 — BESSTIE)** | Phương ngữ tiếng Anh–Anh (`en-UK`) được thu thập từ 2 miền khác hẳn nhau (**Google Reviews** vs **Reddit**). Cần phân tích sâu theo **`source`** vì Google chủ yếu tích cực & hầu như không có mỉa mai, còn Reddit thiên về tiêu cực & mỉa mai cao. |
| **Majumder et al. (2019), Chauhan et al. (ACL 2020)** | **Sentiment** và **Sarcasm** tương quan mạnh: câu mỉa mai hầu hết mang nghĩa tiêu cực ẩn ý. Cần kiểm chứng bảng phối hợp 2×2 `sentiment × sarcasm` bằng $\chi^2$. |
| **Maynard & Greenwood (LREC 2014)** | Sarcasm đặc biệt phổ biến trong văn hóa Anh và làm **đảo cực cảm xúc bề mặt**; dấu hiệu nhận biết gồm cặp từ đối cực (*negative context + positive word*) và từ nhấn mạnh. |
| **Oprea & Magdy (ACL 2020 — iSarcasm)** | Dữ liệu mạng xã hội tự nhiên có tỷ lệ mỉa mai thấp (~7.8% trên `en-UK`) → bắt buộc đánh giá bằng **Macro-F1** thay vì chỉ nhìn Accuracy. |
| **Eke et al. (PLOS ONE 2021), Gupta et al. (2020), Prasad et al. (2017), Ptáček et al. (2014), Mukherjee & Bala (2017)** | Nhấn mạnh vai trò của các đặc trưng phi từ vựng cần khảo sát trước khi train ML truyền thống: **độ dài câu**, **dấu câu (`!`, `?`, `...`, ngoặc kép, ALL-CAPS)**, **từ phủ định**, **từ nối đối lập (`but`, `yet`, `however`)**, **từ điển cảm xúc (`POS/NEG words`)**, **dịch chuyển cảm xúc 2 nửa câu (`polarity_shift`)** và **Top N-grams ($\chi^2$)**. |
| **Jamil et al. (PeerJ CS 2021)** | Nhấn mạnh thách thức **đa miền** (khi chuyển giữa miền Review và diễn đàn Reddit, mô hình ML truyền thống dễ suy giảm hiệu năng) → EDA cần chứng minh sự khác biệt phân phối giữa `google` và `reddit` trên `en-UK`. |
