"""Nhập từng tin trong Terminal và xem hai dự đoán độc lập."""
from .predict import ModelUnavailable, Predictor


def main():
    print("Đang nạp hai bộ lọc SVM...", flush=True)
    try:
        engine = Predictor(spam="svm", offensive="svm")
        print("Nhập một tin tiếng Anh (1–500 ký tự) rồi nhấn Enter.")
        print("Gõ /thoat để kết thúc. Chương trình không lưu tin vào tệp.")
        while True:
            text = input("\nTin nhắn > ")
            if text.strip().casefold() == "/thoat":
                break
            try:
                result = engine.predict(text)
            except ValueError as exc:
                print(f"Vui lòng nhập lại. {exc}.")
                continue
            spam = "Có" if result["spam"] else "Không"
            offensive = "Có" if result["offensive"] else "Không"
            print(f"  Spam       : {spam}")
            print(f"  Xúc phạm   : {offensive}")
    except (KeyboardInterrupt, EOFError):
        print()
    except ModelUnavailable as exc:
        raise SystemExit(f"Không chạy được bộ lọc. {exc}") from exc
    print("Đã kết thúc.")


if __name__ == "__main__":
    main()
