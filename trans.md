# iVideoGPT 迁移操作说明（GitHub 代码 + ModelScope 大文件）

本文档目标：
- 代码（小文件）推送到 GitHub。
- 大文件（数据集、训练日志、权重）不进 GitHub，单独打包上传到 ModelScope。
- 在另一台服务器上拉代码 + 下载大文件并恢复。

## 0. 前提
- 当前项目目录：`/data/liwan/iVideoGPT`
- 你已准备好：
1. GitHub 仓库
2. ModelScope 仓库（建议模型仓库）
3. 两边账号登录权限（SSH 或 HTTPS token）

---

## 1. 配置 `.gitignore`，避免大文件进 Git

```bash
cat >> .gitignore <<'EOF'

# large artifacts
work_dirs/
log_vqgan/
log_trm/
pretrained_models/
*.npz
*.npy
*.mp4
*.gif
*.safetensors
*.pth
*.pt
*.tar
*.tar.gz
*.zip
