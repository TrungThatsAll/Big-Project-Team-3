# Tài liệu tự học Chương 4: Tổ hợp và Xác suất


## 1. Tổ hợp và các cách tiếp cận xác suất

Để đo lường mức độ chắc chắn của một sự kiện trong không gian hữu hạn, ta bắt đầu từ các quy tắc đếm cơ bản. Nếu cần sắp xếp toàn bộ $n$ phần tử khác nhau theo một thứ tự, ta có hoán vị $P_n = n!$. Nếu chỉ chọn ra $k$ phần tử từ $n$ phần tử và có quan tâm đến thứ tự sắp xếp, ta dùng chỉnh hợp $A_n^k = \frac{n!}{(n-k)!}$. Ngược lại, khi thứ tự không quan trọng, ta dùng tổ hợp $C_n^k = \binom{n}{k} = \frac{n!}{k!(n-k)!}$. Trong thực tế lập trình, giai thừa tăng rất nhanh nên khi $n$ lớn, người ta thường chuyển sang tính trong không gian logarit bằng hàm log-gamma để tránh tràn số.

Xác suất của một biến cố $A$, ký hiệu $P(A)$, luôn nằm trong đoạn $[0, 1]$ và có thể hiểu theo ba góc nhìn. Định nghĩa cổ điển lấy tỷ số giữa số trường hợp thuận lợi và tổng số trường hợp đồng khả năng. Định nghĩa hình học mở rộng ý tưởng này sang tỷ số độ dài, diện tích hoặc thể tích trên miền liên tục. Trong khi đó, định nghĩa thống kê (tần suất) lại xem xác suất là giới hạn của tỷ lệ số lần biến cố xảy ra khi ta lặp lại phép thử đủ nhiều lần — đây cũng chính là cơ sở của phương pháp mô phỏng Monte Carlo.

---

## 2. Xác suất có điều kiện, xác suất đầy đủ và định lý Bayes

Khi đã biết trước biến cố $B$ xảy ra (với $P(B) > 0$), không gian mẫu bị thu hẹp lại chỉ còn trong $B$, và xác suất có điều kiện của $A$ khi biết $B$ được tính bằng $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$. Từ đây suy ra công thức nhân $P(A \cap B) = P(B)P(A \mid B)$. Hai biến cố được gọi là độc lập nếu sự xuất hiện của biến cố này không làm thay đổi xác suất của biến cố kia, tức là $P(A \cap B) = P(A)P(B)$.

Nếu không gian mẫu được chia thành một hệ đầy đủ các biến cố xung khắc từng đôi $A_1, A_2, \dots, A_m$, ta có thể tính xác suất của một biến cố $B$ bất kỳ thông qua công thức xác suất đầy đủ:

$$P(B) = \sum_{i=1}^{m} P(A_i) P(B \mid A_i)$$

Kết hợp công thức này với xác suất có điều kiện, ta thu được định lý Bayes — một trong những trụ cột quan trọng nhất của Học máy:

$$P(A_i \mid B) = \frac{P(A_i) P(B \mid A_i)}{P(B)}$$

Trong cách nhìn của Bishop, $P(A_i)$ là xác suất tiên nghiệm (niềm tin ban đầu trước khi có dữ liệu), $P(B \mid A_i)$ là hàm hợp lý (khả năng quan sát dữ liệu $B$ nếu giả thuyết $A_i$ đúng), còn $P(A_i \mid B)$ là xác suất hậu nghiệm (niềm tin đã được cập nhật sau khi thấy dữ liệu). Một mô hình cơ bản khác là lược đồ Bernoulli, mô tả chuỗi $n$ phép thử độc lập mà mỗi phép thử chỉ có hai kết quả là thành công (xác suất $p$) hoặc thất bại (xác suất $1-p$).

---

## 3. Đại lượng ngẫu nhiên và các phân phối quan trọng

Đại lượng ngẫu nhiên $X$ là một hàm ánh xạ mỗi kết quả của phép thử sang một con số thực. Hành vi của $X$ được mô tả hoàn toàn qua hàm phân phối tích lũy $F(x) = P(X \le x)$. Với biến rời rạc, ta dùng hàm khối xác suất $P(X = x_i)$ có tổng bằng $1$; với biến liên tục, ta dùng hàm mật độ xác suất $f(x) \ge 0$ có tích phân trên toàn trục số bằng $1$.

Để tóm gọn đặc tính của một phân phối, ta dùng các đại lượng đặc trưng. Kỳ vọng $E[X]$ cho biết vị trí trung tâm (giá trị trung bình dài hạn). Phương sai $D[X] = E[(X - E[X])^2]$ đo mức độ phân tán của dữ liệu quanh kỳ vọng, hay nói cách khác là mức độ rủi ro. Ngoài ra, mốt ($\text{Mod}$) là giá trị có khả năng xuất hiện cao nhất, còn trung vị ($\text{Med}$) là mốc chia phân phối thành hai nửa có xác suất bằng nhau.

Trong Học máy, có một số họ phân phối xuất hiện liên tục. Ở nhóm rời rạc, phân phối Nhị thức $B(n, p)$ đếm số lần thành công trong $n$ phép thử Bernoulli; phân phối Siêu bội mô tả bài toán rút mẫu không hoàn lại; phân phối Categorical tổng quát hóa Bernoulli cho nhiều hơn hai nhãn; còn phân phối Poisson mô hình hóa số sự kiện xảy ra trong một khoảng thời gian với cường độ $\lambda$. Ở nhóm liên tục, phân phối Đều $U(a, b)$ gán mật độ như nhau trên một đoạn; phân phối Mũ $\text{Exp}(\lambda)$ mô tả thời gian chờ giữa các sự kiện; và quan trọng nhất là phân phối Chuẩn $\mathcal{N}(\mu, \sigma^2)$ có dạng hình chuông đối xứng. Bên cạnh đó, các phân phối như $\chi^2$ và Student ($t$) là nền tảng để xây dựng khoảng tin cậy thống kê, trong khi Beta và Dirichlet thường đóng vai trò làm phân phối tiên nghiệm liên hợp cho xác suất trong suy luận Bayes.

---

## 4. Luật số lớn, xấp xỉ chuẩn và các bất đẳng thức xác suất

Hai định lý giới hạn giải thích vì sao ta có thể dùng dữ liệu mẫu để suy đoán về tổng thể. Luật số lớn khẳng định rằng khi cỡ mẫu $n$ tăng lên vô cùng, trung bình mẫu $\bar{X}_n$ sẽ hội tụ về kỳ vọng lý thuyết $\mu$. Định lý giới hạn trung tâm (CLT) đi xa hơn một bước: bất kể phân phối gốc của dữ liệu có hình dạng thế nào (miễn là có kỳ vọng $\mu$ và phương sai $\sigma^2$ hữu hạn), khi $n$ đủ lớn, phân phối của trung bình mẫu $\bar{X}_n$ sẽ xấp xỉ phân phối chuẩn $\mathcal{N}(\mu, \sigma^2 / n)$.

Khi không biết chính xác hình dạng phân phối, các bất đẳng thức xác suất giúp ta chặn trên rủi ro. Bất đẳng thức Markov áp dụng cho biến không âm $X \ge 0$ với ngưỡng $a > 0$: $P(X \ge a) \le \frac{E[X]}{a}$. Bất đẳng thức Chebyshev dùng thêm thông tin phương sai để chặn xác suất lệch xa kỳ vọng: $P(|X - \mu| \ge \varepsilon) \le \frac{D[X]}{\varepsilon^2}$. Nếu biết thêm hàm sinh mô-men, bất đẳng thức Chernoff cho cận giảm theo hàm mũ chặt hơn nhiều. Cuối cùng, bất đẳng thức Jensen khẳng định rằng với mọi hàm lồi $\varphi$, ta luôn có $\varphi(E[X]) \le E[\varphi(X)]$ — công cụ cực kỳ quen thuộc khi chứng minh các cận dưới trong học máy như ELBO hay thuật toán EM.

---

## 5. Vector ngẫu nhiên và phân phối chuẩn nhiều chiều

Khi làm việc với dữ liệu thực tế có nhiều đặc trưng, ta gom các đại lượng ngẫu nhiên thành một vector ngẫu nhiên $X = (X_1, \dots, X_d)^T$. Với hai biến $(X, Y)$, từ phân phối đồng thời ta có thể cộng (hoặc lấy tích phân) theo một chiều để thu lại phân phối biên của từng biến. Mối liên hệ tuyến tính giữa hai biến được đo bằng hiệp phương sai $\text{Cov}(X, Y) = E[(X - E[X])(Y - E[Y])]$ và phiên bản chuẩn hóa không thứ nguyên là hệ số tương quan $\rho(X, Y) \in [-1, 1]$. Cần lưu ý rằng nếu $X$ và $Y$ độc lập thì $\text{Cov}(X, Y) = 0$, nhưng chiều ngược lại không nhất thiết đúng vì hai biến vẫn có thể phụ thuộc phi tuyến với nhau.

Tổng quát cho $d$ chiều, phân phối chuẩn nhiều chiều $\mathcal{N}(\mu, \Lambda)$ được xác định hoàn toàn bởi vector kỳ vọng $\mu \in \mathbb{R}^d$ và ma trận hiệp phương sai đối xứng xác định dương $\Lambda \in \mathbb{R}^{d \times d}$. Một tính chất rất đẹp của phân phối này là nếu ta phân rã Cholesky $\Lambda = L L^T$ và lấy một vector chuẩn tắc độc lập $Z \sim \mathcal{N}(0, I_d)$, thì phép biến đổi tuyến tính $X = \mu + L Z$ sẽ tạo ra đúng vector ngẫu nhiên tuân theo $\mathcal{N}(\mu, \Lambda)$.

---

## 6. Câu hỏi tự đặt và lời giải

**Câu 1: Tại sao khi tính xác suất nhị thức với $n$ lớn (ví dụ $n = 1000$) trên máy tính, ta không nên tính trực tiếp công thức $C_n^k p^k (1-p)^{n-k}$?**

*Lời giải:* Vì $1000!$ là một con số khổng lồ vượt xa giới hạn biểu diễn của số thực dấu phẩy động `float64` (tối đa khoảng $1.8 \times 10^{308}$), dẫn đến lỗi tràn số (`OverflowError` hoặc ra `inf`), trong khi $p^k$ lại quá nhỏ dễ bị làm tròn về $0$ (`underflow`). Thay vào đó, ta chuyển toàn bộ phép nhân và chia sang phép cộng và trừ trong không gian logarit nhờ hàm $\ln\Gamma(n+1)$, rồi mới lấy hàm mũ $\exp(\cdot)$ ở bước cuối cùng để giữ kết quả luôn chính xác và ổn định.

**Câu 2: Phân biệt nhanh ý nghĩa của $P(A \mid B)$ và $P(B \mid A)$ trong bài toán thực tế?**

*Lời giải:* Hai xác suất này đặt hai giả định hoàn toàn ngược nhau. Ví dụ trong chẩn đoán y khoa, gọi $A$ là sự kiện bệnh nhân thực sự mắc bệnh và $B$ là sự kiện xét nghiệm cho kết quả dương tính. Khi đó $P(B \mid A)$ là độ nhạy của bộ xét nghiệm (nếu đã bị bệnh thì khả năng dương tính là bao nhiêu), còn $P(A \mid B)$ mới là điều bác sĩ và bệnh nhân thực sự quan tâm (khi cầm tờ kết quả dương tính trên tay thì khả năng thực sự mắc bệnh là bao nhiêu). Nếu bệnh rất hiếm ($P(A)$ cực nhỏ), $P(A \mid B)$ có thể vẫn thấp dù $P(B \mid A)$ rất cao.

**Câu 3: Có khi nào hai biến ngẫu nhiên có hiệp phương sai bằng $0$ nhưng vẫn phụ thuộc chặt chẽ vào nhau không?**

*Lời giải:* Có, vì hiệp phương sai chỉ đo lường mối quan hệ tuyến tính. Xét $X$ nhận ba giá trị $\{-1, 0, 1\}$ với xác suất bằng nhau là $1/3$, và đặt $Y = X^2$. Ta tính được $E[X] = 0$ và $E[XY] = E[X^3] = \frac{1}{3}(-1 + 0 + 1) = 0$, suy ra $\text{Cov}(X, Y) = E[XY] - E[X]E[Y] = 0$. Tuy nhiên $Y$ phụ thuộc hoàn toàn vào $X$, bởi chỉ cần biết $X = 0$ là ta chắc chắn $100\%$ rằng $Y = 0$.

**Câu 4: Trong bộ phân loại Categorical Naive Bayes, làm trơn Laplace (cộng thêm tham số $\alpha > 0$) giải quyết vấn đề gì?**

*Lời giải:* Khi dự đoán một mẫu mới, Naive Bayes nhân tất cả xác suất có điều kiện $P(x_j \mid y = c)$ lại với nhau. Nếu một giá trị đặc trưng $x_j$ tình cờ chưa từng xuất hiện ở lớp $c$ trong tập huấn luyện, tần suất đếm được sẽ bằng $0$, kéo theo toàn bộ tích xác suất hậu nghiệm của lớp $c$ bị triệt tiêu về $0$ (hoặc gây lỗi $\ln(0)$ trong không gian log) bất chấp các đặc trưng khác ủng hộ lớp $c$ mạnh đến đâu. Làm trơn Laplace cộng thêm một lượng nhỏ $\alpha$ vào tử số và $\alpha K_j$ vào mẫu số để mọi xác suất ước lượng luôn dương, giúp mô hình ổn định và tổng quát hóa tốt hơn.