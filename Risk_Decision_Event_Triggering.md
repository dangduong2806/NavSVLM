## 5. Risk Decision & Event Triggering

**Mục đích:** Chuyển Danger Score thành quyết định cảnh báo, đồng thời ưu tiên phản ứng nhanh khi xuất hiện nguy cơ cao.

### Input

$$
\boxed{\mathcal X_t^{risk}=\mathcal H_t}
$$

### Processing

#### Bước 1 — Risk Classification

$$
L_{i,t} =
\begin{cases}
0,& S_{i,t}^{danger}<\theta_M\\
1,& \theta_M\leq S_{i,t}^{danger}<\theta_H\\
2,& S_{i,t}^{danger}\geq\theta_H
\end{cases}
$$

Với:

$$
0<\theta_M<\theta_H<1
$$

#### Bước 2 — Immediate High-Risk Trigger

Đề xuất hai điều kiện kích hoạt High:

$$
\boxed{
a_{i,t}^{high} = \mathbb I\left[
(S_{i,t}^{danger}\geq\theta_H \land q_{i,t}^{track}=1)
\lor
(S_{i,t}^{danger}\geq\theta_E \land p_{i,t}\geq\theta_{conf})
\right]
}
$$

Trong đó:

- $\theta_H$: Ngưỡng nguy cơ High.
- $\theta_E\geq\theta_H$: Ngưỡng nguy cơ khẩn cấp.
- $q_{i,t}^{track}\in\{0,1\}$: Biến xác nhận track đã được tracker xác thực.
- $p_{i,t}$: Detection confidence.
- $\theta_{conf}$: Ngưỡng confidence dùng cho điều kiện khẩn.
- $a_{i,t}^{high}$: Quyết định High đối với đối tượng $i$.

Cơ chế này cho phép cảnh báo sớm đối với một detection có nguy cơ rất cao mà không bắt buộc chờ đủ một số frame cố định.

#### Bước 3 — Global Risk

$$
S_t^{max} = \max_{i=1,\ldots,N_t} S_{i,t}^{danger}
$$

$$
\boxed{
L_t =
\begin{cases}
2,& \max_i a_{i,t}^{high}=1\\
1,& S_t^{max}\geq\theta_M\\
0,& S_t^{max}<\theta_M
\end{cases}
}
$$

#### Bước 4 — Event Generation

$$
\boxed{
e_{i,t} = \mathbb I\left[
a_{i,t}^{high}=1 \land a_{i,t-1}^{high}=0
\right]
}
$$

Trong đó:

- $e_{i,t}=1$: Một sự kiện cảnh báo High mới bắt đầu.
- $e_{i,t}=0$: Không có sự kiện High mới cho đối tượng đó.

Một cơ chế nhắc lại theo thời gian có thể được áp dụng đối với sự kiện kéo dài.

### Output

$$
\boxed{
\mathcal E_t = \left\{(id_i,L_{i,t},e_{i,t},\tau_t)\right\}_{i=1}^{N_t}
}
$$
