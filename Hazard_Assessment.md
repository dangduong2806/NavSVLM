# Hazard Assessment

**Mục đích:** Xác định mức nguy hiểm của từng đối tượng dựa trên vị trí hiện tại, quỹ đạo dự đoán, mức độ tiến gần và khả năng đi vào hành lang di chuyển.

Tôi đề xuất chia module này thành bốn bước: xác định hành lang, đánh giá giao cắt, đánh giá tiếp cận và tính Danger Score.

## Input

$$
\boxed{\mathcal X_t^{hazard} = (\mathcal T_t,\mathcal M_t)}
$$

## Processing

### Bước 1 — Walking Corridor Definition

Ở phiên bản đầu tiên, có thể mô hình hóa hành lang di chuyển bằng một vùng hình thang trong tọa độ ảnh chuẩn hóa.

$$
\boxed{\mathcal C = \left\{ (u,v): v_h\leq v\leq1,\ |u-u_c(v)|\leq\frac{\omega(v)}{2} \right\}}
$$

Với:

$$
\omega(v) = \omega_{top} + \frac{v-v_h}{1-v_h}(\omega_{bottom}-\omega_{top})
$$

Trong đó:

- $\mathcal C$: Hành lang di chuyển giả định.
- $u,v$: Tọa độ ảnh chuẩn hóa.
- $v_h$: Giới hạn trên của hành lang.
- $u_c(v)$: Tọa độ tâm hành lang tại hàng ảnh $v$, có thể khởi tạo bằng $0.5$.
- $\omega(v)$: Bề rộng hành lang tại hàng $v$.
- $\omega_{top}$: Bề rộng ở phần xa.
- $\omega_{bottom}$: Bề rộng ở phần gần camera.

### Bước 2 — Corridor Intersection

Xác định vùng đáy bounding box:

$$
B_{i,t}^{foot} = [u_{1,i,t},u_{2,i,t}] \times [v_{2,i,t}-\eta h_{i,t},v_{2,i,t}]
$$

Trong đó:

$$
h_{i,t}=v_{2,i,t}-v_{1,i,t}
$$

Điểm giao cắt hiện tại:

$$
\boxed{C_{i,t}^{now} = \frac{|B_{i,t}^{foot}\cap\mathcal C|}{|B_{i,t}^{foot}|+\epsilon}}
$$

Dự đoán vùng đáy bounding box trong tương lai:

$$
\widehat B_{i,t+\delta}^{foot} = B_{i,t}^{foot} + \delta\mathbf v_{i,t}^{obs}
$$

Trong đó phép cộng biểu thị tịnh tiến vùng ảnh theo vector chuyển động.

Điểm giao cắt dự đoán:

$$
C_{i,t}^{future} = \max_{\delta\in\mathcal P} \frac{|\widehat B_{i,t+\delta}^{foot}\cap\mathcal C|}{|\widehat B_{i,t+\delta}^{foot}|+\epsilon}
$$

Kết hợp:

$$
\boxed{E_{i,t} = \max(C_{i,t}^{now},C_{i,t}^{future})}
$$

Trong đó:

- $B_{i,t}^{foot}$: Vùng đáy bounding box.
- $\eta\in(0,1]$: Tỷ lệ chiều cao bbox sử dụng.
- $C_{i,t}^{now}$: Mức giao cắt hành lang hiện tại.
- $C_{i,t}^{future}$: Mức giao cắt hành lang dự đoán.
- $\mathcal P$: Tập các mốc dự đoán, chẳng hạn $\{\Delta_p/2,\Delta_p\}$.
- $E_{i,t}\in[0,1]$: Điểm liên quan đến hành lang di chuyển.

### Bước 3 — Proximity Estimation

$$
\boxed{P_{i,t} = \operatorname{clip}\left(\frac{v_{2,i,t}-v_h}{1-v_h},0,1\right)}
$$

Trong đó:

- $P_{i,t}$: Điểm proximity.
- $v_{2,i,t}$: Tọa độ đáy bbox đã chuẩn hóa.
- $\operatorname{clip}(x,0,1)$: Phép giới hạn giá trị vào đoạn $[0,1]$.

### Bước 4 — Time-to-Contact Estimation

Đặt chiều cao bbox chuẩn hóa:

$$
h_{i,t}=v_{2,i,t}-v_{1,i,t}
$$

Tốc độ thay đổi kích thước bbox:

$$
\dot h_{i,t} = \frac{h_{i,t}-h_{i,t-1}}{\Delta\tau_t}
$$

Ước lượng TTC bằng độ giãn nở hình ảnh:

$$
\boxed{TTC_{i,t} = \frac{h_{i,t}}{\dot h_{i,t}},\qquad \dot h_{i,t}>0}
$$

Chuẩn hóa điểm nguy cơ TTC:

$$
T_{i,t} = \begin{cases}
\exp(-TTC_{i,t}/\tau_0), & \text{TTC hợp lệ} \\
0, & \text{không có TTC hợp lệ}
\end{cases}
$$

Trong đó:

- $TTC_{i,t}$: Time-to-Contact xấp xỉ, đơn vị giây.
- $\dot h_{i,t}$: Tốc độ thay đổi chiều cao bbox.
- $\tau_0>0$: Hằng số thời gian chuẩn hóa.
- $T_{i,t}\in[0,1]$: Điểm nguy cơ do vật thể tiến gần.

Ước lượng TTC từ tốc độ giãn nở ảnh là nguyên lý đã được nghiên cứu trong thị giác và cảnh báo tiếp cận.

Nguồn tham khảo trong nội dung gốc: pubmed.ncbi.nlm.nih.gov+1

### Bước 5 — Motion Score

$$
\boxed{V_{i,t} = \operatorname{clip}\left(\frac{speed_{i,t}}{v_{ref}},0,1\right)}
$$

Trong đó:

- $V_{i,t}$: Điểm chuyển động.
- $speed_{i,t}$: Tốc độ ảnh sau bù chuyển động camera.
- $v_{ref}>0$: Tốc độ tham chiếu cùng đơn vị.

### Bước 6 — Danger Score

Tôi đề xuất kết hợp các đặc trưng bằng:

$$
\boxed{S_{i,t}^{danger} = E_{i,t}\left[1-(1-P_{i,t})(1-T_{i,t})(1-\rho V_{i,t})\right]}
$$

Với:

$$
0\leq\rho\leq1
$$

Trong đó:

| Ký hiệu | Ý nghĩa |
| --- | --- |
| $S_{i,t}^{danger}$ | Danger Score của đối tượng $i$ |
| $E_{i,t}$ | Mức liên quan đến hành lang |
| $P_{i,t}$ | Điểm proximity |
| $T_{i,t}$ | Điểm nguy cơ từ TTC |
| $V_{i,t}$ | Điểm chuyển động |
| $\rho$ | Hệ số điều chỉnh đóng góp của tốc độ ảnh |

$$
\boxed{0\leq S_{i,t}^{danger}\leq1}
$$

Đây là **hàm hợp nhất nguy cơ được đề xuất cho phiên bản đầu tiên của NavSVLM**, không phải một xác suất va chạm đã được hiệu chuẩn.

Cách kết hợp này cho phép đánh giá cả vật thể đứng yên gần hành lang và vật thể đang chuyển động vào hành lang.

## Output

$$
\boxed{\mathcal H_t = \left\{ id_i,\, S_{i,t}^{danger},\, E_{i,t},\, P_{i,t},\, TTC_{i,t} \right\}_{i=1}^{N_t}}
$$
