# Báo Cáo Chi Tiết Dự Án
## Deep Reinforcement Learning cho Quản Lý Tồn Kho Cửa Hàng Apple

**Mục lục**
1. [Tổng quan dự án](#1-tong-quan-du-an)
2. [Cấu trúc thư mục](#2-cau-truc-thu-muc)
3. [Giải thích từng file](#3-giai-thich-tung-file)
4. [Các khái niệm nền tảng](#4-cac-khai-niem-nen-tang)
5. [Quy trình huấn luyện](#5-quy-trinh-huan-luyen)
6. [Kết quả thí nghiệm](#6-ket-qua-thi-nghiem)
7. [So sánh với bài báo gốc](#7-so-sanh-voi-bai-bao-goc)
8. [Vấn đề hiện tại & hướng cải thiện](#8-van-de-hien-tai-va-huong-cai-thien)
9. [Hướng phát triển tương lai](#9-huong-phat-trien-tuong-lai)

---

## 1. Tổng quan dự án

### 1.1. Mô tả bài toán

Xây dựng hệ thống quản lý tồn kho thông minh cho **cửa hàng bán lẻ sản phẩm Apple tại Việt Nam** sử dụng **Deep Reinforcement Learning (DRL)**.

**Bối cảnh:**
- Cửa hàng kinh doanh 5 nhóm sản phẩm chính: **iPhone, iPad, MacBook, Apple Watch, AirPods**
- Nguồn hàng nhập từ **nhà phân phối Apple chính thức tại Việt Nam**
- Hàng vận chuyển đến **kho trung tâm** trước khi phân phối đến **khu vực bán hàng**
- Nhu cầu biến động theo: ngày trong tuần, dịp lễ, khuyến mãi, mùa tựu trường, ra mắt sản phẩm mới

**Mục tiêu:** Duy trì tồn kho hợp lý, tối thiểu hóa tổng chi phí vận hành.

**Phương pháp:** Mô hình hóa bài toán dưới dạng MDP, sử dụng thuật toán SAC-AlphaLR.

### 1.2. Luồng hoạt động

`
Mỗi ngày (1 time step):
  1. Agent quan sát STATE: tồn kho, nhu cầu, chi phí, ngân sách, diện tích kho
  2. Agent đưa ra ACTION: số lượng nhập cho 5 sản phẩm
  3. Môi trường xử lý: kiểm tra ràng buộc (ngân sách, diện tích m²) -> nhập hàng -> bán hàng -> tính chi phí
  4. REWARD = -(Procurement + Storage + Transport + Shortage + Overstock_Penalty)
  5. Lưu (s, a, r, s') vào Replay Buffer
  6. Agent học từ mini-batch ngẫu nhiên
`

---

## 2. Cấu trúc thư mục

`
Reinforcement-Learning-with-Inventory-Inbounding/
|
|-- config.py                      # Cấu hình tham số
|-- train.py                       # Huấn luyện môi trường gốc
|-- evaluate.py                    # Đánh giá model
|-- requirements.txt               # Thư viện cần thiết
|-- PROJECT_REPORT.md              # Báo cáo này
|
|-- env/                           # Môi trường mô phỏng
|   |-- inventory_env.py           #   Gốc (single-echelon)
|   |-- demand_generator.py        #   Sinh nhu cầu đơn giản
|   |-- advanced_demand_generator.py # 3 bộ sinh nhu cầu nâng cao
|   |-- multi_echelon_env.py       #   Đa cấp (kho + bán lẻ)
|   |-- perishable_env.py          #   Hàng hư hỏng
|   |-- stochastic_env.py          #   Rủi ro cung ứng
|
|-- agent/                         # Thuật toán RL
|   |-- actor.py                   #   Policy network
|   |-- critic.py                  #   Value network
|   |-- sac_alphalr.py             #   SAC-AlphaLR
|   |-- replay_buffer.py           #   Bộ nhớ trải nghiệm
|
|-- utils/                         # Tiện ích
|   |-- cost_functions.py          #   Tính chi phí
|   |-- logger.py                  #   Ghi log + vẽ đồ thị
|
|-- experiments/                   # Hệ thống thí nghiệm
|   |-- run.py                     #   Chạy thí nghiệm
|   |-- analyze.py                 #   Phân tích kết quả
|   |-- logger.py                  #   Logger cho thí nghiệm
|   |-- results/                   #   Đầu ra (biểu đồ, bảng)
|
|-- docx/                          # Tài liệu tham khảo
|-- models/checkpoints/            # Model đã huấn luyện
`

---

## 3. Giải thích từng file

### 3.1. config.py

**Vai trò:** File cấu hình trung tâm.

**Các tham số chính:**
- PRODUCTS = [\"iphone\", \"ipad\", \"macbook\", \"apple_watch\", \"airpods\"]
- INITIAL_INVENTORY = [50, 40, 20, 30, 60] (tồn đầu kỳ)
- MAX_CAPACITY = [200, 150, 80, 120, 250] (sức chứa tối đa cửa hàng)
- MIN_INVENTORY = [20, 15, 8, 10, 30] (tồn kho an toàn)
- PURCHASE_COST = [25tr, 18tr, 35tr, 10tr, 4tr] VND (giá nhập thực tế)
- PROCUREMENT_WEIGHT = [1.0, 0.9, 0.95, 0.85, 0.8] (trọng số alpha_f,l)
- STORAGE_COST = [5000, 4000, 8000, 3000, 1000] VND/ngày
- TRANSPORT_COST = [50000, 40000, 70000, 25000, 10000] VND
- SHORTAGE_PENALTY = [100K, 80K, 150K, 50K, 30K] VND
- DAILY_BUDGET = 2 tỷ VND, TRANSPORT_CAPACITY = 150
- **FOOTPRINT_M2** = [0.020, 0.035, 0.060, 0.010, 0.008] (m² chiếm dụng/đơn vị sản phẩm)
- **WAREHOUSE_AREA_M2** = 40.0 (tổng diện tích kho trung tâm, m²)
- **BUFFER_MULTIPLIER** = 1.5 (hệ số bộ đệm cho từng sản phẩm trước khi phạt overstock)
- **OVERSTOCK_WEIGHT** = 2% * PURCHASE_COST (chi phí phạt cho tồn kho thừa, VND/đơn vị)
- **AVG_DAILY_DEMAND** = [5, 3, 1, 2, 6] (nhu cầu trung bình mỗi ngày)
- **REPLENISHMENT_CYCLE_DAYS** = 20 (số ngày bộ đệm kho phải dự trữ)
- EPISODE_LENGTH = 365 ngày, REWARD_SCALE = 1e-8

### 3.2. env/inventory_env.py

**Vai trò:** Môi trường gốc (single-echelon retail). Kế thừa gym.Env.

**State (37 chiều):** inventory(5) + demand(5) + purchase_cost(5) + storage_cost(5) + transport_cost(5) + shortage_penalty(5) + procurement_weight(5) + budget_remaining(1) + transport_remaining(1)

**Action (5 chiều):** [iPhone, iPad, MacBook, Watch, AirPods] quantity

**step(action):**
1. Clip, round action vào [MIN_ORDER, MAX_ORDER]
2. Kiểm tra budget (ngày + từng sp) -> scale nếu vượt
3. Kiểm tra transport capacity -> scale nếu vượt
4. Inventory += action (giới hạn MAX_CAPACITY)
5. Sales = min(inventory, demand); inventory -= sales
6. Tính: Procurement + Storage + Transport + Shortage
7. Reward = -TotalCost * REWARD_SCALE

### 3.3. env/demand_generator.py

**Vai trò:** Sinh nhu cầu Gaussian đơn giản.
- mean = [5, 3, 1, 2, 6], std = [2, 1, 1, 1, 3]
- demand = max(0, normal(mean, std))
- **Hạn chế:** Không mùa vụ, không xu hướng, không sự kiện.

### 3.4. env/advanced_demand_generator.py

**Vai trò:** 3 bộ sinh nhu cầu nâng cao.

**(a) SeasonalDemandGenerator:** demand = base * dow_factor * seasonal * trend + event_boost
- dow_factor: Thứ 2=0.85 -> CN=1.15
- seasonal: 1 + 0.3*sin(2pi*day/365)
- events: 15 sự kiện (Flash Sale, Spring Event...)

**(b) ProductLaunchDemandGenerator:** Ra mắt sản phẩm
- iPhone launch (day 30): peak 3.0x
- MacBook launch (day 150): peak 2.5x
- AirPods launch (day 340): peak 3.5x

**(c) HolidayDemandGenerator:** Dịp lễ
- Tết (d20): 2.5x, Black Friday (d300): 2.8x, Giáng Sinh (d330): 2.2x

### 3.5. env/multi_echelon_env.py

**Vai trò:** 2-tier (warehouse + retail). State 64 chiều (thêm total_area_utilization), action 10 chiều, lead time 2 ngày.

**Ràng buộc mới:**
- **Diện tích kho (m²):** Tổng area_occupied = sum(inventory * FOOTPRINT_M2) phải <= WAREHOUSE_AREA_M2. Thay thế ràng buộc số lượng đơn vị cũ.
- **Phạt Overstock:** Mỗi sản phẩm tính target_buffer = MIN_INVENTORY + BUFFER_MULTIPLIER * AVG_DAILY_DEMAND * REPLENISHMENT_CYCLE_DAYS. Nếu warehouse_inventory > target_buffer, bị phạt OVERSTOCK_WEIGHT * (vượt quá).

**Hàm Reward cập nhật:**
Reward = -(Procurement_Cost + WH_Storage + Retail_Storage + Transport + Shortage_Penalty + **Overstock_Penalty**) * REWARD_SCALE

### 3.6. env/perishable_env.py

**Vai trò:** Hàng có hạn sử dụng. SHELF_LIFE = [180, 240, 365, 365, 365] ngày. FIFO.

### 3.7. env/stochastic_env.py

**Vai trò:** Lead time 3 ngày + supply uncertainty ~95%.

### 3.8. agent/actor.py

**Vai trò:** Policy network. 3 lớp Linear(256->256->action_dim) + ReLU.
- sample(state): Normal + tanh -> stochastic action (training)
- act(state): tanh(mean) -> deterministic action (evaluation)

### 3.9. agent/critic.py

**Vai trò:** Twin Q-networks. Giảm overestimation bias.

### 3.10. agent/sac_alphalr.py

**Vai trò:** Thuật toán SAC-AlphaLR chính.
- gamma=0.99, tau=0.005, target_entropy=-action_dim
- Auto alpha: L(alpha) = -alpha * (log_prob + H_target)
- 6 bước train: target Q -> critic -> actor -> alpha -> soft update

### 3.11. agent/replay_buffer.py

**Vai trò:** Bộ nhớ 1 triệu transitions. Circular buffer, batch_size=256.

### 3.12. utils/cost_functions.py

**Vai trò:** Hàm tính chi phí: procurement + storage + transport + shortage.

### 3.13. utils/logger.py

**Vai trò:** Ghi log + vẽ đồ thị (cũ). episodes.csv + 5 PNG.

### 3.14. train.py

**Vai trò:** Huấn luyện môi trường gốc (500 ep). 1000 steps random trước.

### 3.15. evaluate.py

**Vai trò:** Đánh giá model đã train trên 1 episode.

### 3.16. experiments/run.py

**Vai trò:** Hệ thống thí nghiệm mới - so sánh 4 môi trường. Lưu .npy + JSON.

### 3.17. experiments/analyze.py

**Vai trò:** Phân tích kết quả. Sinh biểu đồ, bảng LaTeX, báo cáo.

### 3.18. experiments/logger.py

**Vai trò:** Logger dạng numpy arrays.

---

## 4. Các khái niệm nền tảng

### 4.1. Reinforcement Learning là gì?

RL là nhánh của ML, nơi **agent** học cách ra quyết định bằng cách tương tác với môi trường và nhận phần thưởng.

**Áp dụng:**
- Agent: SAC-AlphaLR
- Môi trường: Cửa hàng Apple
- Hành động: Số lượng nhập hàng
- Phần thưởng: -Tổng chi phí
- Mục tiêu: Policy tối ưu -> tối thiểu chi phí dài hạn

### 4.2. Markov Decision Process (MDP)

Khung toán học (S, A, P, R, gamma). Tính Markov: tương lai chỉ phụ thuộc hiện tại.

Mục tiêu: pi* = argmax E[sum gamma^t * R_t]

### 4.3. Soft Actor-Critic (SAC)

DRL state-of-the-art cho action liên tục.
- Actor-Critic + Off-policy + Maximum Entropy
- J(pi) = E[sum R + alpha * H(pi)]
- Twin Q: giảm overestimation bias

### 4.4. SAC-AlphaLR

Cải tiến SAC: alpha tự động, learning rate tự động (Adam).
- L(alpha) = -alpha * (log_prob + H_target)
- H_target = -action_dim
- Entropy cao -> alpha giảm. Entropy thấp -> alpha tăng.

### 4.5. Single vs Multi-Echelon

Single: Nhà PP -> Cửa hàng -> Khách
Multi: Nhà PP -> Kho TT -> Cửa hàng -> Khách

Multi-Echelon giảm bullwhip effect, pooling rủi ro.

---

## 5. Quy trình huấn luyện

`ash
pip install -r requirements.txt
python train.py              # 500 episodes, ~2-3h CPU
python evaluate.py           # Đánh giá model
python experiments/run.py    # So sánh 4 môi trường
python experiments/analyze.py # Phân tích kết quả
`

**Quá trình học của agent:**
- Ep 1-10: ngẫu nhiên, chi phí cao
- Ep 10-50: bắt đầu học, cải thiện dần
- Ep 50-100: khám phá cân bằng
- Ep 100+: hội tụ gần tối ưu

---

## 6. Kết quả thí nghiệm

| Environment | Avg Cost (VND) | Best Cost (VND) | Stockout | Train Time |
|---|---|---|---|---|
| **Single-Echelon (Original)** | 66,213,886,051 | 41,276,441,008 | 0.5238 | 2950.7s |
| **Multi-Echelon (2-Tier)** | 118,687,889,198 | 69,061,837,856 | **0.0022** | 2165.6s |
| **Perishable Inventory** | 84,465,786,313 | 42,448,903,064 | 0.6184 | 1930.3s |
| **Stochastic Supply** | 91,828,834,800 | 42,195,639,000 | 0.6085 | 1900.9s |

Kết quả chi tiết trong: experiments/results/ (biểu đồ PNG, bảng .tex/.md, báo cáo)

---
## 7. So sánh với bài báo gốc

| Khía cạnh | Bài báo (Zhang 2025) | Dự án Apple |
|---|---|---|
| Domain | FMCG generic | Apple Store VN |
| Số cấp | 4 (Mfg-CW-RDC-Retail) | 1-2 |
| Sản phẩm | 30-70 | 5 |
| Nhu cầu | 1 dataset ổn định | Seasonal/holiday/launch |
| Expiration | Có PT nhưng ko rõ test | Có môi trường riêng |
| Lead time | Không | Có (3 ngày) |
| Baseline | OP, PSO, SAC | Chưa có |
| Kết quả | Stockout 2.21% | Stockout 0.22% (multi) |

**Gaps dự án giải quyết:**
1. Nhu cầu ổn định -> 3 loại demand phức tạp
2. Không expiration -> PerishableEnv
3. Không lead time -> StochasticEnv
4. Một domain -> Apple Store

---
## 8. Vấn đề hiện tại & hướng cải thiện

| Vấn đề | Ảnh hưởng | Giải pháp |
|---|---|---|
| select_action deterministic | Thiếu thám hiểm | Dùng sample() thay act() |
| Chỉ 100 episodes | Chưa hội tụ | Chạy 300-500 episodes |
| Thiếu baselines | Ko so sánh được | Thêm OP, SAC, rule-based |
| So sánh raw cost | Ko công bằng | Chuẩn hóa cost/unit |

---
## 9. Hướng phát triển tương lai

1. **3-Echelon Env** (Distributor -> Warehouse -> Retail)
2. **Multi-objective** (cost + carbon + customer satisfaction)
3. **Hierarchical RL** (1 agent/cấp)
4. **Baseline methods** (OP, PSO, SAC, rule-based)
5. **Real data** (dữ liệu bán hàng thực)
6. **Web dashboard** cho quản lý

---

*Báo cáo được tạo ngày 26/06/2026*
