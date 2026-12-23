# Cộng tác trong nhóm

1. Đồng bộ main bằng git pull --ff-only trước khi tạo nhánh. Dùng feature/ecg-analysis, feature/eeg-analysis, feature/ui hoặc fix/eeg-cache tùy công việc.
2. Mỗi nhánh xử lý một thay đổi. Báo trước cho người cùng nhóm khi sửa models, DSP_Core, cấu hình hoặc giao diện chung.
3. Giữ phép tính trong src/labs, phối hợp nhiều bước trong src/backend/services và dựng giao diện trong src/app. Tái sử dụng hàm của labs khi chạy research.
4. Chạy [kiểm thử](docs/testing.md). Khi thay đổi thuật toán, ghi rõ bản ghi, kênh, tham số và kết quả trước/sau. Tránh ghi đè bảng đối chiếu.
5. Chọn từng file bằng git add, kiểm tra git diff --cached và git status. Không thêm dữ liệu cá nhân, khóa truy cập, cache, bản đóng gói hoặc tệp tạm. Kiểm tra quyền chia sẻ của cả ảnh chụp và kết quả dẫn xuất trước khi công bố.
6. Đặt tên commit như feat(ecg): add detector hoặc test(eeg): check epoch selection. Mở Pull Request vào main, đính kèm kết quả kiểm thử và ảnh nếu có thay đổi giao diện. Thành viên còn lại kiểm tra trước khi hợp nhất.
