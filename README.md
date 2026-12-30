# Nhuộm H&E ảo sinh thiết tiêu hóa: mô hình CUT

## Mô hình

CUT chuyển ảnh mô chưa nhuộm sang ảnh H&E, học từ ảnh không ghép cặp. Gói này train CUT từ đầu trên 5 fold chia theo bệnh nhân.

Mỗi fold: 41.000 bước, batch 4, ảnh 384 × 384, float32, lr 2e-4 giữ nguyên nửa đầu rồi giảm đều về 0. Mọi thiết lập đã khóa giống nhau cho cả 5 fold; `train.py` từ chối nếu bị đổi. Dữ liệu tải về không có ảnh test.

## Máy cần có

- Mac Studio chip Apple, macOS 14 trở lên, Python 3.12 bản arm64.
- Bộ nhớ: CUT dùng khoảng 33 GB khi chạy trên A100. Bộ nhớ trên Mac do `kiem_tra.py` đo và in ra.
- Ổ đĩa: khoảng 150 GB cho dữ liệu 5 fold, tính cả tệp tải về (bốn gói dùng chung) và 10 GB cho kết quả của gói này.

| Bộ nhớ máy | Chạy CUT |
|---|---|
| 32 GB | Không đủ |
| 64 GB | Chỉ chạy một mình CUT, đóng ứng dụng khác |
| 96 GB | Đủ cho CUT, không đủ cho cả bốn mô hình |
| 256 GB | Đủ chạy cùng lúc cả bốn mô hình (ước tính tổng khoảng 170 GB) |

macOS chỉ cho GPU dùng một phần bộ nhớ máy, khoảng 2/3 đến 3/4. Không giảm batch để vừa bộ nhớ, vì kết quả sẽ không so sánh được.

Trên A100 mỗi fold mất 4,6 giờ. Thời gian trên Mac chưa đo; `kiem_tra.py` sẽ ước tính trên chính máy đó.

Máy Mac ít bộ nhớ (16 đến 24 GB) chỉ dùng để thử mã: làm theo [THU_TREN_MAC_IT_BO_NHO.md](THU_TREN_MAC_IT_BO_NHO.md), không theo các bước dưới đây.

## Cài đặt

Mở Terminal trong thư mục `vhe-cut`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Mỗi lần mở cửa sổ Terminal mới, vào lại thư mục này và chạy `source .venv/bin/activate`.

## Kiểm tra máy

Chạy được ngay, chưa cần dữ liệu:

```bash
python kiem_tra.py --gia-lap
```

Lệnh này kiểm tra máy, so phép tính trên GPU với CPU, train thử vài bước, lưu rồi chạy tiếp. Chỉ train khi dòng cuối ghi `KẾT LUẬN: ĐẠT, có thể train.` Nếu chưa đạt, gửi lại tệp `logs/kiem_tra.json`.

## Tải dữ liệu

1. Mở Google Drive bằng tài khoản Google đã nhận chia sẻ, vào **Được chia sẻ với tôi**, mở thư mục `Virtual_HE_GI`.
2. Tải cả thư mục về máy. Google có thể tách thành nhiều tệp zip: tải hết, không cần giải nén, để nguyên trong `Downloads`.
3. Khi tải xong, chạy:

```bash
python tai_du_lieu.py
python kiem_tra.py
```

Lệnh đầu tự tìm dữ liệu trong `Downloads` hoặc trong Google Drive cài trên máy, đối chiếu với `SHA256SUMS.txt`, rồi giải nén vào `../vhe-data`. Bốn gói dùng chung thư mục này nên chỉ làm một lần, mỗi fold mất vài phút. Nếu còn thiếu, lệnh in rõ thiếu fold nào; tải thêm rồi chạy lại. Nếu để dữ liệu ở chỗ khác: `python tai_du_lieu.py --tu ĐƯỜNG_DẪN`.

Tệp tải về không bị sửa hay xóa; khi cả 5 fold đã `ĐẠT` có thể tự xóa để lấy lại đĩa. Dữ liệu chỉ có phần train và val, không có ảnh test. Xin không chia sẻ dữ liệu.

## Train

Một fold:

```bash
python train.py --fold 0
```

Cả 5 fold, lần lượt:

```bash
python chay_tat_ca.py
```

Để chạy cùng lúc bốn mô hình, mở bốn cửa sổ Terminal, mỗi cửa sổ một gói, và chạy `python chay_tat_ca.py` trong từng cửa sổ. Bốn mô hình chia nhau một GPU nên mỗi mô hình chậm hơn khi chạy riêng.

Theo dõi tiến độ: `tail -f runs/fold_0/log.jsonl`.

## Chạy tiếp khi bị ngắt

Chạy lại đúng lệnh cũ. Chương trình lưu trạng thái mỗi 500 bước hoặc 20 phút, tùy mốc nào đến trước, và tự chạy tiếp từ lần lưu gần nhất. Fold đã xong được bỏ qua.

Muốn dừng: bấm `Ctrl+C` một lần và chờ chương trình lưu xong. Không xóa hay sửa tệp trong `runs`, không sửa mã nguồn giữa chừng.

## Gửi kết quả về

Sau khi một fold xong:

```bash
python dong_goi_ket_qua.py --fold 0
```

Làm tương tự với fold 1, 2, 3, 4, rồi gửi các tệp trong thư mục `results`. Mỗi fold có 8 bộ sinh: bước 10.250, 20.500, 30.750 và 41.000, mỗi bước một bản trung bình trượt (`ema`) và một bản hiện tại (`raw`).

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| Python đang chạy qua Rosetta | Cài Python 3.12 bản arm64, xóa thư mục `.venv` và cài lại |
| Sai phiên bản thư viện | Chạy lại `python -m pip install -r requirements.lock` |
| Phép tính không đạt | Cập nhật macOS, cài lại thư viện, gửi `logs/kiem_tra.json` |
| HẾT BỘ NHỚ GPU | Đóng ứng dụng khác hoặc chạy ít mô hình hơn cùng lúc, rồi chạy lại lệnh cũ |
| Giá trị không hữu hạn (NaN/Inf) | Dừng fold đó, gửi `runs/fold_*/log.jsonl`; checkpoint tốt gần nhất vẫn còn |
| Không chạy tiếp vì dữ liệu hoặc thiết lập khác với lần chạy trước | Khôi phục mã gốc của gói và dữ liệu đã tải, không sửa tệp trong `runs` |
| Fold đang được train ở một cửa sổ khác | Đóng cửa sổ kia hoặc để nó chạy tiếp |
