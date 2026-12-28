"""Kiểm tra HTTP bằng các dòng nguyên bản UCI. Chỉ gọi API loopback."""
import httpx

from app.uci import archive, rows


def main():
    if not archive().is_file():
        raise SystemExit("Thiếu UCI. Chạy python -m app.uci trước.")
    source = {i: text for i, _, text in rows(archive().read_bytes()) if i in (2, 3, 1086)}
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=60) as client:
        health = client.get("/health").raise_for_status().json()
        print("GET /health", health)
        for i, text in source.items():
            res = client.post("/predict", json={"text": text})
            print(f"UCI dòng {i}, {len(text.strip())} ký tự, HTTP {res.status_code}")
            if res.is_success:
                body = res.json()
                print({k: body[k] for k in ("message_id", "spam", "offensive", "spam_version", "offensive_version")})
            expected = 422 if i == 1086 else (200 if health["ready"] else 503)
            if res.status_code != expected:
                raise SystemExit("Phản hồi không khớp trạng thái đầu lần chạy.")


if __name__ == "__main__":
    main()
