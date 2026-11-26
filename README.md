# DS201 – Lab 4: Encoder–Decoder & Attention cho Dịch máy Anh–Việt (small-PhoMT)

Dự án cài đặt và so sánh 3 kiến trúc dịch máy Anh–Việt dựa trên LSTM 3 lớp (`hidden_dim = 256`), tối ưu bằng Adam và đánh giá bằng **ROUGE-L** (giữ nguyên dấu tiếng Việt) trên bộ dữ liệu `small-PhoMT`:

1. **Bài 1 (`configs/none.json`):** Encoder–Decoder 3-layer LSTM không có Attention.
2. **Bài 2 (`configs/bahdanau.json`):** Encoder–Decoder 3-layer LSTM + Bahdanau Additive Attention (kèm trực quan hóa heatmap attention).
3. **Bài 3 (`configs/luong.json`):** Encoder–Decoder 3-layer LSTM + Luong Global General Attention (input-feeding).

## Cấu trúc thư mục

```text
.
├── configs/
│   ├── none.json           # Cấu hình Bài 1
│   ├── bahdanau.json       # Cấu hình Bài 2
│   └── luong.json          # Cấu hình Bài 3
├── outputs/
│   ├── none/               # Kết quả Bài 1 (best_model.pt, history.json, summary.json, samples.json, learning_curves.png)
│   ├── bahdanau/           # Kết quả Bài 2 (thêm attention_1.png .. attention_3.png)
│   ├── luong/              # Kết quả Bài 3 (best_model.pt, history.json, summary.json, samples.json, learning_curves.png)
│   ├── compare_bahdanau_vs_luong.png   # Biểu đồ so sánh Bahdanau vs Luong
│   └── comparison_summary.csv          # Bảng tổng hợp chỉ số 3 mô hình
├── src/
│   ├── __init__.py
│   ├── artifacts.py        # Quản lý đường dẫn output (Kaggle/Local), JSON & checkpoint
│   ├── data.py             # Chuẩn hóa EN/VI, Vocabulary, Dataset & DataLoader
│   ├── models.py           # Encoder, BahdanauAttention, LuongAttention, Decoder, Seq2Seq
│   ├── metrics.py          # ROUGE-L 
│   ├── train.py            # Vòng lặp huấn luyện, đánh giá, greedy decoding & run_experiment()
│   └── report.py           # Hiển thị kết quả: show_result(), show_pair(), results_frame()
├── main.ipynb              # Notebook chạy chính trên Kaggle
├── requirements.txt
└── .gitignore
```

## Kết quả thực nghiệm (`outputs/`)

Huấn luyện 10 epochs trên GPU (`small-PhoMT` sau lọc `max_words=50`: train 18,607 / dev 1,901 / test 1,786 cặp câu; từ điển: 8,943 EN / 4,003 VI):

- Chi tiết lịch sử loss/ROUGE-L, câu dịch mẫu và biểu đồ từng mô hình xem trong [outputs/comparison_summary.csv](outputs/comparison_summary.csv) và các thư mục `outputs/none/`, `outputs/bahdanau/`, `outputs/luong/`.
