# BÀI LÀM: BÀI 2 - CƠ CHẾ TOKENIZATION & CONTEXT WINDOW

## 1. CƠ CHẾ TOKENIZATION VÀ ĐẶC THÙ XỬ LÝ TIẾNG VIỆT

### 1.1. Khái niệm Tokenization
Tokenization là quá trình biến đổi chuỗi văn bản thô (Raw Text) thành các đơn vị nhỏ hơn gọi là Token (có thể là từ, một phần của từ, hoặc thậm chí là ký tự đơn lẻ). Các mô hình ngôn ngữ lớn (LLM) không trực tiếp xử lý chuỗi ký tự mà thao tác trên chuỗi các con số đại diện cho các Token này (Token IDs). Hầu hết các mô hình phổ biến hiện nay (Llama, Qwen) sử dụng các thuật toán phân đoạn subword như Byte-Pair Encoding (BPE) để cân bằng giữa kích thước bộ từ điển (Vocabulary) và khả năng biểu diễn từ ngữ.

### 1.2. Lý do Tiếng Việt tiêu tốn nhiều Token hơn Tiếng Anh
* **Tập dữ liệu huấn luyện (Training Data Bias):** Bộ từ điển Tokenizer của đa số LLM hiện nay được xây dựng dựa trên tập dữ liệu mà Tiếng Anh chiếm tỷ trọng áp đảo (>80%). Do đó, các từ Tiếng Anh thông dụng thường được đại diện trọn vẹn bởi 1 token (ví dụ: `programming` = 1 token).
* **Đặc thù ký tự và Dấu thanh (Diacritics):** Tiếng Việt là ngôn ngữ đơn lập, sử dụng bảng chữ cái Latinh kết hợp hệ thống dấu phụ và dấu thanh đặc trưng (á, à, ả, ã, ạ, ê, ơ, ư,...). Khi đi qua bộ Tokenizer BPE không tối ưu riêng cho Tiếng Việt, các ký tự có dấu thường bị tách lẻ thành nhiều byte hoặc các subword rất nhỏ. Vì vậy, cùng một nội dung truyền tải, số lượng token của văn bản Tiếng Việt thường cao hơn đáng kể so với Tiếng Anh (ví dụ: từ `máy tính xách tay` có thể bị tách thành 4–6 tokens).

---

## 2. PHÂN TÍCH HIỆN TƯỢNG VÀ NGUYÊN NHÂN TRÀN CONTEXT WINDOW

### 2.1. Phân tích thông số hệ thống
* **Độ dài Token của Input (Tài liệu + Prompt):** ~12,000 tokens.
* **Giới hạn Context Window mặc định của Qwen2.5-Coder:7B trên Ollama:** 8,192 tokens.

### 2.2. Hiện tượng xảy ra
Khi gửi request chứa toàn bộ tài liệu 12,000 tokens kèm prompt tóm tắt đến Ollama, hệ thống sẽ gặp hiện tượng **Tràn Context Window (Context Window Truncation / Overflow)**.

### 2.3. Nguyên nhân kỹ thuật
Context Window (Cửa sổ ngữ cảnh) đại diện cho tổng số lượng token tối đa mà mô hình có thể tiếp nhận và xử lý trong **một lượt tương tác duy nhất (bao gồm cả Prompt đầu vào + Response đầu ra)**. Vì dung lượng Input (~12,000 tokens) vượt quá ngưỡng tối đa cho phép của Ollama (8,192 tokens), Ollama buộc phải thực hiện cơ chế **Cắt gọt (Truncation)**: tự động cắt bỏ một phần lớn dữ liệu đầu vào (thường là phần đầu hoặc phần giữa/cuối) để ép tổng số token về mức tối đa 8,192.

### 2.4. Hậu quả đối với chất lượng tóm tắt
* **Mất mát thông tin nghiêm trọng (Information Loss):** Bản tóm tắt sẽ hoàn toàn bỏ qua các đoạn văn bản đã bị hệ thống cắt bỏ.
* **Hiện tượng "Ảo giác" (Hallucination):** Khi mất ngữ cảnh đầu vào, mô hình có thể tự suy đoán hoặc đưa ra nội dung tóm tắt không chính xác với tài liệu kỹ thuật ban đầu.
* **Bị ngắt quãng đầu ra (Output Truncation):** Do Input đã chiếm trọn không gian 8,192 tokens của Context Window, mô hình không còn dung lượng trống dành cho Output Tokens, dẫn đến việc câu trả lời bị dừng đột ngột giữa chừng (`finish_reason: length`).

---

## 3. CÁC GIẢI PHÁP KỸ THUẬT KHẮC PHỤC

Để giải quyết bài toán tóm tắt tài liệu 12,000 tokens bằng mô hình local mà vẫn bảo toàn nội dung, ta có thể áp dụng 2 giải pháp kỹ thuật sau:

### Giải pháp 1: Mở rộng Context Window trong Modelfile của Ollama (Cấu hình phần cứng & mô hình)
Mặc dù Ollama mặc định đặt `num_ctx` là 8,192 để tối ưu tài nguyên, kiến trúc mô hình gốc Qwen2.5-Coder:7B hỗ trợ Context Window lớn hơn nhiều (lên đến 32,768 tokens).

* **Cách thực hiện:** Tạo một file cấu hình `Modelfile` tùy chỉnh để tăng thuộc tính `num_ctx`:
  ```dockerfile
  FROM qwen2.5-coder:7b
  # Mở rộng Context Window lên 16,384 tokens (đủ chứa 12,000 tokens input + không gian cho output)
  PARAMETER num_ctx 16384
  ```

* **Lệnh khởi tạo:**
  ```bash
  ollama create qwen2.5-custom -f ./Modelfile
  ```

* **Đánh giá:**
  * *Ưu điểm:* Giữ nguyên ngữ cảnh liền mạch của toàn bộ tài liệu trong một request duy nhất mà không cần sửa code ứng dụng.
  * *Nhược điểm:* Đòi hỏi máy chủ/GPU phải có dung lượng VRAM/RAM đủ lớn để chịu tải `num_ctx = 16384`.

### Giải pháp 2: Áp dụng kỹ thuật Chia nhỏ & Tóm tắt phân tầng (Chunking & MapReduce Pattern)
Trong trường hợp tài nguyên phần cứng hạn chế không thể tăng `num_ctx`, giải pháp tối ưu nhất là xử lý ở tầng ứng dụng (Spring Boot / LangChain) thông qua mô hình MapReduce.

* **Cách thực hiện:**
  1. **Bước 1 (Chunking):** Chia tài liệu 12,000 tokens thành 3 đoạn nhỏ (mỗi đoạn ~4,000 tokens), đảm bảo vừa vặn với kích thước cửa sổ 8,192.
  2. **Bước 2 (Map Phase):** Gửi 3 request song song hoặc tuần tự đến Ollama để tóm tắt riêng từng đoạn. Thu được 3 bản tóm tắt ngắn (mỗi bản ~300 tokens).
  3. **Bước 3 (Reduce Phase):** Gom 3 bản tóm tắt ngắn lại thành một Prompt tổng hợp (~900 tokens) và gửi request cuối cùng đến Ollama để sinh ra **Bản tóm tắt toàn diện**.

* **Sơ đồ luồng xử lý (MapReduce):**
  $$\text{Tài liệu gốc (12k tokens)} \xrightarrow{\text{Chunking}} \begin{cases} \text{Chunk 1 (4k)} \xrightarrow{\text{Ollama}} \text{Summary 1} \\ \text{Chunk 2 (4k)} \xrightarrow{\text{Ollama}} \text{Summary 2} \\ \text{Chunk 3 (4k)} \xrightarrow{\text{Ollama}} \text{Summary 3} \end{cases} \xrightarrow{\text{Reduce}} \text{Bản tóm tắt hoàn chỉnh}$$

* **Đánh giá:**
  * *Ưu điểm:* Hoạt động ổn định trên các máy tính có cấu hình phần cứng trung bình/yếu mà không sợ tràn VRAM.
  * *Nhược điểm:* Tăng thời gian xử lý chung do phải thực hiện nhiều lượt gọi API (4 request) thay vì một request duy nhất.
