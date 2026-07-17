# Tối ưu nhập hàng bằng học tăng cường

Dự án mô phỏng quyết định nhập hàng theo tuần cho năm nhóm sản phẩm: iPhone,
iPad, MacBook, Apple Watch và AirPods. Mục tiêu là lựa chọn lượng nhập phù hợp
với tồn kho, dự báo nhu cầu và các đợt cao điểm để giảm tổng chi phí vận hành,
hạn chế thiếu hàng và sử dụng diện tích kho hiệu quả.

> Báo cáo nộp cuối kỳ: [REL-REPORT-FINAL.pdf](REL-REPORT-FINAL.pdf)

## Bài toán

Mỗi episode mô phỏng 52 tuần. Tại mỗi tuần, agent quan sát trạng thái kho và
đưa ra năm lượng nhập hàng, tương ứng với năm sản phẩm.

- **Trạng thái:** tồn kho, dự báo nhu cầu, tín hiệu thời gian/ngày lễ và các
  thông tin vận hành đã được chuẩn hóa.
- **Hành động:** lượng nhập của từng sản phẩm, bị chặn bởi giới hạn đặt hàng.
- **Chi phí:** mua hàng, lưu kho và thiếu hàng.
- **Doanh thu:** được tính từ số lượng bán thực tế.
- **Mục tiêu:** học chính sách cân bằng giữa chi phí, lợi nhuận, mức phục vụ và
  sức chứa kho.

Dự án dùng bốn chính sách để đối chiếu:

| Chính sách | Đặc điểm | Vai trò |
|---|---|---|
| Ngẫu nhiên | Chọn lượng nhập ngẫu nhiên | Mốc so sánh cơ sở |
| Q-learning | Bảng Q, cập nhật off-policy | Mô hình rời rạc dễ giải thích |
| SARSA | Bảng Q, cập nhật on-policy | Đánh giá chính sách đang thực hiện |
| SAC-AlphaLR | Actor-Critic cho hành động liên tục | Mô hình chính của bài toán |

SAC dùng hai mạng Critic để hạn chế đánh giá Q quá cao. Hệ số entropy `alpha`
được học tự động, nhờ đó agent cân bằng giữa khám phá và khai thác trong quá
trình huấn luyện.

## Cấu trúc mã nguồn

```text
agent/                 Các agent Q-learning, SARSA và SAC
env/                   Môi trường kho, nhu cầu và ràng buộc vận hành
dashboard/backend/     API FastAPI và dữ liệu mô phỏng
dashboard/frontend/    Dashboard kho 3D
ui/app.py              Dashboard phân tích bằng Streamlit
outputs/actor.pth       Checkpoint SAC dùng cho bản demo
tests/                  Kiểm thử môi trường và logic ứng dụng
config.py               Tham số sản phẩm, chi phí và sức chứa
Makefile                Các lệnh chạy Dashboard 3D
REL-REPORT-FINAL.pdf    Báo cáo cuối kỳ
```

Trong `agent/`:

- `actor.py`: sinh lượng nhập liên tục và ánh xạ về miền hành động hợp lệ.
- `critic.py`: hai mạng Q độc lập của SAC.
- `replay_buffer.py`: lưu và lấy mẫu các chuyển tiếp kinh nghiệm.
- `sac_alphalr.py`: cập nhật Actor, Critic, alpha và mạng Critic mục tiêu.
- `q_learning.py`: Q-learning với trạng thái tồn kho/dự báo đã rời rạc hóa.
- `sarsa.py`: SARSA dùng hành động kế tiếp của chính sách hiện tại.

## Cài đặt

Yêu cầu Python 3.10 trở lên và Node.js 18 trở lên.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make dashboard-install
```

Trên Windows, kích hoạt môi trường bằng `.venv\Scripts\activate` trước khi cài
thư viện. Lệnh `make` phù hợp với macOS/Linux; các lệnh chạy riêng bên dưới có
thể dùng trên mọi hệ điều hành.

## Chạy Dashboard 3D

Đây là giao diện demo chính của dự án:

```bash
make dashboard
```

Mở `http://localhost:5175`. Dashboard cho phép:

- quan sát hàng được đưa vào/lấy ra khỏi kệ theo từng tuần;
- chuyển giữa SAC, Q-learning, SARSA và chính sách ngẫu nhiên;
- cấu hình nhu cầu thường ngày và hệ số ngày lễ;
- xem biểu đồ chi phí, doanh thu, lợi nhuận, thiếu hàng và lượng nhập;
- tạm dừng, tiếp tục, chọn tuần và điều chỉnh tốc độ mô phỏng.

Nếu máy không có `make`, chạy hai terminal:

```bash
python -m uvicorn dashboard.backend.app:app --reload --port 8010
```

```bash
cd dashboard/frontend
npm install
npx vite --port 5175
```

## Chạy Dashboard Streamlit

Streamlit là giao diện phân tích bổ sung, tập trung vào bảng và biểu đồ so sánh:

```bash
streamlit run ui/app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal, thường là
`http://localhost:8501`. Chọn các tham số ở thanh bên rồi nhấn **Chạy mô phỏng
năm** để tạo kết quả 52 tuần.

## Kiểm thử

Kiểm thử riêng phần Dashboard 3D:

```bash
make dashboard-test
cd dashboard/frontend && npm run build
```

Kiểm thử toàn bộ mã Python:

```bash
python -m pytest -q
```

## Dữ liệu và checkpoint

`outputs/actor.pth` là checkpoint SAC dành cho trạng thái 26 chiều và hành động
5 chiều của môi trường bán lẻ theo tuần. Backend kiểm tra kích thước checkpoint
trước khi chạy để tránh nạp nhầm mô hình từ một cấu hình thí nghiệm khác.

Các tham số nghiệp vụ mặc định nằm trong `config.py`. Người dùng nên thay đổi
nhu cầu và hệ số mùa vụ trực tiếp trên Dashboard; chỉ sửa `config.py` khi cần
thay đổi ràng buộc nền như sức chứa, chi phí hoặc giới hạn đặt hàng.

## Huấn luyện và đánh giá SAC

Huấn luyện lại checkpoint cho đúng môi trường tuần của Dashboard:

```bash
python pipeline.py --ep 200
```

Chỉ đánh giá checkpoint hiện có trên kịch bản cố định:

```bash
python pipeline.py --eval
```

Pipeline và Dashboard dùng cùng kích thước trạng thái 26, hành động 5 và cùng
đường dẫn `outputs/actor.pth`, vì vậy checkpoint mới có thể được nạp trực tiếp
vào cả Dashboard 3D và Streamlit.
