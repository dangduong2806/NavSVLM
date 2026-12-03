# Segmentation-guided Adaptive Trapezoidal Safety Corridor (SATSC)

## Mục tiêu

Xác định hành lang hình thang thích ứng theo từng frame, dựa trên segmentation mask của PIDNet và vật thể gần nhất phía trước, phục vụ module phát hiện nguy hiểm của NavSVLM.

Hành lang là vùng tham chiếu hình học để đánh giá nguy cơ, không phải vùng đã được xác nhận an toàn. Phương pháp dưới đây là đề xuất, chưa được kiểm chứng thực nghiệm.

## Input và Output

- **Input:** segmentation mask $M_t$ từ PIDNet, tập bounding box $\mathcal B_t$ từ Object Tracker tại frame $t$, kích thước ảnh $W\times H$.
- **Output:** bốn đỉnh hình thang, mask hành lang $\mathcal C_t$, ID vật thể giới hạn hành lang $i^*$ và điểm liên quan đến hành lang của từng vật thể.

## Atomic mathematical steps

### Step 01 — Chuẩn hóa tọa độ

Với pixel $(u,v)$, dùng hệ tọa độ ảnh liên tục trên $[0,1]^2$:

$$
x=\frac{u}{W},\qquad y=\frac{v}{H}.
$$

Gốc tọa độ ở góc trên trái; $y$ tăng từ trên xuống. Biên dưới ảnh là $y=1$.

### Step 02 — Xác định vị trí tham chiếu người dùng

$$
P_{\mathrm{ego}}=(0.5,1).
$$

Giả thiết camera hướng về phía trước, tâm ngang ảnh tương ứng với hướng tiến của người dùng. Đây là điểm tham chiếu trong ảnh, không phải tọa độ 3D của người dùng.

### Step 03 — Tạo binary walkable mask

Gọi $S_t(x,y)$ là nhãn ngữ nghĩa và $\mathcal K_{\mathrm{walk}}$ là tập lớp được phép xét là bề mặt có thể đi qua:

$$
M_t(x,y)=\mathbb{1}[S_t(x,y)\in\mathcal K_{\mathrm{walk}}].
$$

Tập lớp do cấu hình xác định; không mặc định toàn bộ lớp `road` là an toàn cho người đi bộ.

### Step 04 — Chọn vùng mặt đường liên thông

Tách các thành phần liên thông của $M_t$. Chọn thành phần $\Omega_t$ kết nối với một vùng seed nhỏ gần $P_{\mathrm{ego}}$ ở đáy ảnh:

$$
\Omega_t=\operatorname{CC}_{\mathrm{ego}}(M_t).
$$

Nếu không xác định được thành phần phù hợp, đánh dấu corridor không hợp lệ thay vì tự chọn một vùng không liên quan.

### Step 05 — Trích xuất biên trái và phải

Với mỗi hàng $y$ có dữ liệu hợp lệ, đặt:

$$
X_t(y)=\{x:(x,y)\in\Omega_t\}.
$$

$$
x_L(y)=\min X_t(y),\qquad x_R(y)=\max X_t(y).
$$

Gọi $Y_t$ là tập các hàng có biên quan sát được đáng tin cậy. Nếu một hàng có nhiều khoảng rời nhau, hai cực trị chỉ biểu diễn đường bao ngoài, không chứng minh phần giữa là trống.

### Step 06 — Xấp xỉ hai biên bằng đường thẳng

$$
L_t(y)=a_Ly+b_L,\qquad R_t(y)=a_Ry+b_R.
$$

Ước lượng bằng Least Squares:

$$
(a_L,b_L)=\arg\min_{a,b}\sum_{y\in Y_t}(x_L(y)-ay-b)^2,
$$

$$
(a_R,b_R)=\arg\min_{a,b}\sum_{y\in Y_t}(x_R(y)-ay-b)^2.
$$

### Step 07 — Xác định hành lang sơ bộ

Gọi $y_0\in[0,1)$ là giới hạn quan sát phía xa được cấu hình:

$$
\widetilde{\mathcal C}_t=\{(x,y):y_0\le y\le1,\ L_t(y)\le x\le R_t(y)\}.
$$

Kiểm tra $|Y_t|\ge2$ (ít nhất hai hàng phân biệt) và $0\le L_t(y)<R_t(y)\le1$ tại hai đầu khoảng $[y_0,1]$. Do hai biên tuyến tính, kiểm tra hai đầu là đủ cho điều kiện này trên toàn khoảng. Nếu không đạt, đánh dấu hành lang không hợp lệ. Độ rộng đáy gần nên lớn hơn hoặc bằng đáy xa nếu yêu cầu hình thang thu hẹp về phía trước.

### Step 08 — Biểu diễn vật thể và điểm tiếp xúc mặt đất

Với mỗi bounding box đã chuẩn hóa:

$$
B_i=(x_i^{\min},y_i^{\min},x_i^{\max},y_i^{\max}),\qquad i=1,\ldots,N_t.
$$

Điểm đại diện ở giữa cạnh dưới:

$$
P_i=\left(\frac{x_i^{\min}+x_i^{\max}}{2},y_i^{\max}\right).
$$

Cạnh dưới bounding box được ký hiệu:

$$
F_i=[x_i^{\min},x_i^{\max}]\times\{y_i^{\max}\}.
$$

### Step 09 — Lọc vật thể phía trước trong hành lang sơ bộ

$$
\mathcal O_{\mathrm{front}}=\{i:F_i\cap\widetilde{\mathcal C}_t\ne\varnothing\}.
$$

Tương đương đồng thời thỏa mãn:

$$
\begin{aligned}
y_0&\le y_i^{\max}\le1,\\
x_i^{\max}&\ge L_t(y_i^{\max}),\\
x_i^{\min}&\le R_t(y_i^{\max}).
\end{aligned}
$$

### Step 10 — Xác định vật thể gần nhất phía trước

Nếu $\mathcal O_{\mathrm{front}}\ne\varnothing$:

$$
i^*=\arg\max_{i\in\mathcal O_{\mathrm{front}}}y_i^{\max}.
$$

Nếu nhiều vật thể đồng hạng, có thể lưu toàn bộ ID đồng hạng; tất cả cho cùng giới hạn hình thang.

$y_i^{\max}$ chỉ là đại lượng xấp xỉ độ gần trên mặt phẳng ảnh, không phải khoảng cách thực tế.

### Step 11 — Xác định giới hạn xa của hình thang

$$
y_{\mathrm{far}}=
\begin{cases}
y_{i^*}^{\max},&\mathcal O_{\mathrm{front}}\ne\varnothing,\\
y_0,&\mathcal O_{\mathrm{front}}=\varnothing.
\end{cases}
$$

Không có vật thể phía trước thì $i^*=\mathrm{null}$. Khi $y_{\mathrm{far}}=1$, hành lang suy biến thành đoạn thẳng; giữ thông tin vật thể giới hạn để đánh giá nguy hiểm, không diễn giải đây là trạng thái an toàn.

### Step 12 — Tính bốn đỉnh Safety Corridor

$$
\begin{aligned}
A_t&=(L_t(1),1),\\
B_t&=(R_t(1),1),\\
C_t&=(R_t(y_{\mathrm{far}}),y_{\mathrm{far}}),\\
D_t&=(L_t(y_{\mathrm{far}}),y_{\mathrm{far}}).
\end{aligned}
$$

Hai đáy song song với trục $x$, hai cạnh bên được suy ra từ segmentation mask.

### Step 13 — Xây dựng Safety Corridor hoàn chỉnh

$$
\boxed{\mathcal C_t=\{(x,y):y_{\mathrm{far}}\le y\le1,\ L_t(y)\le x\le R_t(y)\}}.
$$

Binary mask tương ứng:

$$
M_{\mathrm{corridor},t}(x,y)=\mathbb{1}[(x,y)\in\mathcal C_t].
$$

### Step 14 — Tính Corridor Overlap theo công thức ban đầu

Với $|B_i|>0$:

$$
S_{\mathrm{corridor}}^{(i)}=\frac{\operatorname{Area}(B_i\cap\mathcal C_t)}{\operatorname{Area}(B_i)}\in[0,1].
$$

**Hạn chế:** vì hình thang kết thúc tại $y_{i^*}^{\max}$, vật thể gần nhất chỉ tiếp xúc với biên trên của hình thang và có thể nhận điểm diện tích bằng 0. Không dùng riêng điểm này để loại bỏ vật thể nguy hiểm.

### Step 15 — Điểm giao cạnh dưới (hiệu chỉnh đề xuất)

Để nhận biết vật thể giới hạn hành lang, tính tỷ lệ cạnh dưới nằm trong hành lang sơ bộ:

$$
S_{\mathrm{foot}}^{(i)}=
\begin{cases}
\dfrac{\max(0,\min(x_i^{\max},R_t(y_i^{\max}))-\max(x_i^{\min},L_t(y_i^{\max})))}{x_i^{\max}-x_i^{\min}},& y_0\le y_i^{\max}\le1,\\
0,&\text{otherwise}.
\end{cases}
$$

Công thức áp dụng cho bounding box có chiều rộng dương. Có thể cung cấp đồng thời $S_{\mathrm{foot}}^{(i)}$ và cờ $\mathbb{1}[i\in\mathcal O_{\mathrm{front}}]$ cho module `danger_score`. Cờ vẫn nhận biết trường hợp hai biên chỉ tiếp xúc. Không loại bỏ vật thể ngoài corridor vì chúng có thể xâm nhập theo thời gian.

## Công thức cốt lõi

$$
\boxed{
\begin{aligned}
L_t(y)&=a_Ly+b_L,\\
R_t(y)&=a_Ry+b_R,\\
y_{\mathrm{far}}&=\max_{i\in\mathcal O_{\mathrm{front}}} y_i^{\max},\\
\mathcal C_t&=\{(x,y):y_{\mathrm{far}}\le y\le1,\ L_t(y)\le x\le R_t(y)\}.
\end{aligned}
}
$$

Công thức $\max$ áp dụng khi tập vật thể phía trước không rỗng; nếu rỗng sử dụng $y_0$ như Step 11.

## Giả thiết và giới hạn

- Camera tương đối ổn định, mặt đất gần phẳng; $y_{\max}$ có thể sai lệch do địa hình, camera pitch và che khuất.
- Hai biên tuyến tính chỉ là xấp xỉ; hình thang có thể chứa cả vùng không đi được trong segmentation mask.
- $y_0$, tập lớp walkable, vùng seed và tiêu chí chọn hàng đáng tin cậy chưa có giá trị cụ thể; cần xác định theo dữ liệu thực nghiệm.
- Step 15 và các kiểm tra hợp lệ là bổ sung kỹ thuật so với công thức ban đầu; không thay đổi nguyên lý hình thang kết thúc tại vật thể gần nhất.
- Không suy ra khoảng cách theo mét hoặc đưa ra hướng dẫn di chuyển thực tế chỉ từ hành lang này.
