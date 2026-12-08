# Báo Cáo Phân Tích Khám Phá Dữ Liệu (EDA) — Tiếng Anh–Anh (`en-UK`, BESSTIE)

> [!NOTE]
> **Tóm tắt nhanh (`en-UK`):** Sau khi lọc riêng phương ngữ tiếng Anh–Anh (`en-UK`), bộ dữ liệu gồm **3.208 mẫu** (`2.822` Train + `386` Valid) thuộc 2 miền (`google`, `reddit`). Dữ liệu **không có giá trị thiếu**, nhưng có **mất cân bằng rất mạnh ở Sarcasm (~7.77%)**, **tương quan cực mạnh giữa `source` và nhãn ($\text{Cramér's } V = 0.6068$)**, và **98.80% câu mỉa mai mang cảm xúc tiêu cực**.

```mermaid
flowchart LR
    A["Dữ liệu en-UK (3,208 mẫu)\nTrain: 2,822 | Valid: 386"] --> B["Chất lượng dữ liệu\n0 Missing | 8 Dup Train | 4 Overlap"]
    B --> C["Univariate EDA\nSarcasm=7.8% | Skew=2.61"]
    C --> D["Multivariate & VIF\n98.8% Sarcasm là Neg | VIF=183.6 (word_count)"]
    D --> E["Tiền xử lý đề xuất\nKhử trùng | log1p | StandardScaler | class_weight='balanced'"]
```

## 1. Tổng quan & Kiểm tra chất lượng dữ liệu (Data Quality)

Dữ liệu chỉ giữ lại các mẫu thuộc phương ngữ tiếng Anh–Anh (`variety = en-UK`) gồm 5 cột:
- `source`: `google` (Google Places Reviews) và `reddit` (bình luận trên các diễn đàn Anh quốc).
- `variety`: cố định `en-UK`.
- `text`: văn bản tiếng Anh–Anh thô.
- `sentiment`: `0` = Tiêu cực (*Negative*), `1` = Tích cực (*Positive*).
- `sarcasm`: `0` = Không mỉa mai (*Not Sarcastic*), `1` = Có mỉa mai (*Sarcastic*).

| Tập dữ liệu | Số dòng (`en-UK`) | Missing Values | Trùng lặp nội bộ (`Exact / Norm`) | Trùng chéo `Train ∩ Valid` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train.csv`** | **2.822** | **0** trên 5 cột | `7` exact / `8` normalized | `4` mẫu chuẩn hóa | Nên loại 8 dòng trùng nội bộ và 4 dòng trùng `Valid` |
| **`valid.csv`** | **386** | **0** trên 5 cột | `0` / `0` | — | Sạch hoàn toàn, cùng tỷ lệ phân tầng với `train.csv` |

---

## 2. Phân tích đơn biến (Univariate Analysis)

### 2.1. Phân phối nguồn thu thập và Mất cân bằng lớp

![Quy mô en-UK và phân phối nhãn](01_uk_splits_and_class_balance.png)

- **Nguồn dữ liệu (`source`):** Google Reviews chiếm đa số (**1.817 / 2.822 = 64.39%** ở Train và **248 / 386 = 64.25%** ở Valid), còn lại là Reddit (**35.61%** ở Train, **35.75%** ở Valid).
- **Biến mục tiêu `sentiment` (Cân bằng tốt):** Lớp `1` (*Positive*) chiếm **52.23%** (1.474 vs 1.348) ở Train và **52.33%** (202 vs 184) ở Valid.
- **Biến mục tiêu `sarcasm` (Mất cân bằng rất nặng — ~1 : 11.9):** Lớp `1` (*Sarcastic*) chỉ chiếm **7.76%** (`219 / 2.822`) ở Train và **7.77%** (`30 / 386`) ở Valid.

> [!IMPORTANT]
> Với tỷ lệ mỉa mai chỉ **7.77%**, một mô hình đoán toàn `0` vẫn đạt Accuracy **92.23%** nhưng vô dụng hoàn toàn. Do đó, bắt buộc phải đánh giá bằng **Macro-F1** và dùng `class_weight="balanced"` (hoặc resampling) khi huấn luyện.

### 2.2. Phân phối độ dài văn bản & Biến đổi Logarit

![Phân phối độ dài từ trước và sau biến đổi log1p trên en-UK](03_uk_text_length_distributions_log.png)

Trên toàn bộ **3.208** mẫu `en-UK`:
- Độ dài ký tự (`char_len`): trung bình **325.87** ($\text{std} = 289.57$), trung vị **257**, `[Q1, Q3] = [138, 406]`, dài nhất **3.088** ký tự ($\text{skewness} = 2.565$).
- Số từ (`word_count`): trung bình **59.64** ($\text{std} = 53.53$), trung vị **47**, `[Q1, Q3] = [25, 75]`, tối đa **569** từ ($\text{skewness} = 2.605$).
- Sau khi áp dụng biến đổi $\log(1 + \text{word\_count})$, độ lệch giảm từ **`2.605`** xuống còn **`-0.523`** (gần phân phối chuẩn hơn), rất có lợi cho các mô hình tuyến tính.

---

## 3. Phân tích đa biến (`Sentiment × Sarcasm` & `Source`)

![Phân tích đa biến en-UK theo Source và Nhãn mục tiêu](02_uk_multivariate_source_and_labels.png)

### 3.1. Tương quan giữa `sentiment` và `sarcasm`
Kiểm định Chi-Square trên 3.208 mẫu `en-UK` xác nhận mối liên hệ rất mạnh giữa hai nhãn:
$$\chi^2 = 279.65, \quad p = 8.95 \times 10^{-63}, \quad \text{Cramér's } V = 0.2953$$
- Trong tổng số **249** câu mỉa mai (`sarcasm = 1`), có tới **246 câu (98.80%) mang nhãn tiêu cực (`sentiment = 0`)**, và chỉ có vỏn vẹn **3 câu (1.20%)** mang nhãn tích cực (`sentiment = 1`).

### 3.2. Sự phân hóa cực mạnh theo miền dữ liệu (`google` vs `reddit`)

| Kiểm định | $\chi^2$ | $p$-value | Cramér's $V$ | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| `source` × `sentiment` | **1181.22** | $7.37 \times 10^{-259}$ | **0.6068** | **Rất mạnh** — Google 74.82% tích cực; Reddit 88.54% tiêu cực |
| `source` × `sarcasm` | **478.63** | $4.25 \times 10^{-106}$ | **0.3863** | **Mạnh** — Google chỉ 0.05% mỉa mai; Reddit 21.70% mỉa mai |

- Gần như toàn bộ câu mỉa mai tiếng Anh–Anh (`en-UK`) đều xuất phát từ **Reddit (21.70%)**, trong khi Google Reviews chỉ chiếm **0.05%**. Việc đưa đặc trưng miền (`is_reddit`) vào mô hình sẽ giúp phân tách ranh giới cực kỳ hiệu quả.

---

## 4. Đặc trưng ngôn ngữ, Kiểm định Mann–Whitney U & Đa cộng tuyến (VIF)

![Đặc trưng ngôn ngữ theo Sentiment và Sarcasm trên en-UK](04_uk_linguistic_features_vs_targets.png)

### 4.1. Kiểm định Mann–Whitney U

| Đặc trưng ngôn ngữ | `Sentiment=0` vs `1` (Mean) | $p$-value (Sentiment) | `Sarcasm=0` vs `1` (Mean) | $p$-value (Sarcasm) |
| :--- | :---: | :---: | :---: | :---: |
| `word_count` | 56.22 vs 62.78 | $1.36 \times 10^{-15}$ | **62.21 vs 29.18** | $2.28 \times 10^{-41}$ |
| `n_pos_words` | **0.63 vs 3.36** | $< 10^{-300}$ | **2.21 vs 0.27** | $2.17 \times 10^{-52}$ |
| `n_neg_words` | **0.96 vs 0.41** | $9.46 \times 10^{-41}$ | 0.70 vs 0.36 | $4.85 \times 10^{-6}$ |
| `n_negation` | **1.00 vs 0.48** | $4.08 \times 10^{-35}$ | 0.74 vs 0.52 | $3.31 \times 10^{-3}$ |
| `n_qmark` (dấu `?`) | **0.23 vs 0.04** | $8.60 \times 10^{-41}$ | **0.11 vs 0.31** | $1.41 \times 10^{-14}$ |
| `n_excl` (dấu `!`) | 0.24 vs 0.37 | $6.06 \times 10^{-12}$ | 0.32 vs 0.14 | $2.70 \times 10^{-3}$ |
| `polarity_shift` | 0.79 vs 1.59 | $2.20 \times 10^{-75}$ | 1.27 vs 0.47 | $1.21 \times 10^{-24}$ |

- Các câu mỉa mai `en-UK` có xu hướng **ngắn bằng một nửa** câu thường (`29.18` từ vs `62.21` từ) và dùng **dấu hỏi tu từ `?` nhiều gấp ~2.7 lần** (`0.305` vs `0.115`).

### 4.2. Ma trận tương quan Pearson & Kiểm tra đa cộng tuyến (VIF)

![Ma trận tương quan Pearson và kiểm tra VIF trên en-UK](05_uk_correlation_heatmap_and_vif.png)

- Mọi đặc trưng ngôn ngữ độc lập đều có $\text{VIF} < 2.1$ (`n_qmark = 1.058`, `n_allcaps = 1.065`, `n_excl = 1.100`, `n_negation = 1.480`, `avg_word_len = 1.517`, `polarity_shift = 1.531`, `n_intensifier = 1.637`, `n_counterfactual = 1.652`, `co_pos_neg = 1.779`, `n_neg_words = 1.904`, `n_pos_words = 2.059`).
- Chỉ riêng cặp `char_len` ($\text{VIF} = 175.46$) và `word_count` ($\text{VIF} = 183.64$) cộng tuyến mạnh với nhau → cần **bỏ `char_len`**, chỉ giữ `log1p(word_count)` và `avg_word_len`.

---

## 5. Top 15 N-grams phân biệt cao nhất ($\chi^2$)

![Top 15 N-grams phân biệt Sentiment và Sarcasm trên en-UK](06_uk_top_discriminative_terms.png)

- **Sentiment:** Các từ đánh giá tích cực (`great`, `friendly`, `delicious`, `lovely`, `excellent`, `good food`) đối lập rõ với từ vựng thảo luận tiêu cực trên Reddit (`people`, `shit`, `fucking`, `money`, `just`).
- **Sarcasm:** Phản ánh mạnh cụm từ đặc trưng của bình luận Reddit Anh quốc kết hợp dấu hiệu câu ngắn, tu từ → kết hợp **TF-IDF (1–2 grams)** với **chọn lọc đặc trưng Pearson/Chi-Square** và **đặc trưng ngữ cảnh** (Eke et al., 2021) là hướng đi tối ưu cho đồ án ML truyền thống.

---

## 6. Kết luận & Đề xuất Tiền xử lý cho mô hình `en-UK`

1. **Làm sạch dữ liệu:** Khử 8 dòng trùng chuẩn hóa trong `train.csv` và 4 dòng giao thoa với `valid.csv`; làm sạch URL, `@user`, nhưng giữ lại từ phủ định (`not, never`) và từ nối đối lập (`but, yet, however`).
2. **Xử lý biến số & đa cộng tuyến:** Dùng `log1p(word_count)` (loại `char_len`), chuẩn hóa `StandardScaler` trước khi đưa vào Logistic Regression / SVM.
3. **Xử lý mất cân bằng `sarcasm` (7.77%):** Bật `class_weight="balanced"` và tối ưu theo **Macro-F1**.
4. **Khai thác biến miền & liên kết tác vụ:** Đưa biến `is_reddit` vào bộ đặc trưng và liên kết xác suất Sentiment hỗ trợ Sarcasm do **98.80%** mẫu mỉa mai `en-UK` nằm ở `sentiment = 0`.
