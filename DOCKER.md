# CALM Demo - Docker

## Quick Start

### GPU版 (NVIDIA GPU必須)
```bash
docker compose up -d
```

### CPU版 (GPUなし)
```bash
docker compose -f docker-compose.cpu.yml up -d
```

## アクセス
ブラウザで http://localhost:7860 を開く

## ビルドのみ
```bash
docker compose build
```

## ログ確認
```bash
docker compose logs -f
```

## 停止
```bash
docker compose down
```

## モデルデータの削除
```bash
docker volume rm calm_calm-models
```

## 配布用イメージの作成
```bash
# ビルド
docker build -t calm-demo:latest .

# エクスポート
docker save calm-demo:latest | gzip > calm-demo.tar.gz

# 配布先でインポート
docker load < calm-demo.tar.gz
docker run -p 7860:7860 --gpus all calm-demo:latest
```

## 注意事項
- 初回起動時にモデル(約1.7GB)をダウンロードします
- GPU版はNVIDIA Container Toolkitが必要です
- CPU版は動作が遅くなります
