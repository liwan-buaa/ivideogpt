# iVideoGPT 迁移说明（GitHub 代码 + ModelScope 大文件）

本文档给你一套可直接执行的迁移流程：
- 代码走 GitHub。
- 数据集/权重/日志等大文件不进 GitHub，打包后放 ModelScope。
- 新服务器拉代码后再取回大文件并解包。

## 1. 在当前服务器准备并推送代码（不含大文件）

### 1.1 进入项目目录
```bash
cd /data/liwan/iVideoGPT
```
解释：切到项目根目录，后续所有命令都在这里执行。

### 1.2 配置 `.gitignore`（忽略大文件）
```bash
cat > .gitignore <<'EOF'
# large artifacts
work_dirs/
log_vqgan/
log_trm/
pretrained_models/

# large data/checkpoints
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

# python cache
__pycache__/
*.pyc
EOF
```
解释：覆盖写入 `.gitignore`，让上述目录和大文件后缀不被 Git 跟踪。

### 1.3 如果这些大文件曾被 Git 跟踪，取消跟踪（不删本地文件）
```bash
git rm -r --cached work_dirs log_vqgan log_trm pretrained_models 2>/dev/null || true
```
解释：
- `--cached` 只从 Git 索引移除，不删除磁盘文件。
- `2>/dev/null || true` 表示即使某些目录未被跟踪也不中断流程。

### 1.4 提交并推送到 GitHub
```bash
git add -A
git commit -m "chore: prepare repo for cross-server migration"
git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin <你的GitHub仓库地址>
git push -u origin main
```
解释：
- `git add -A`：把本次变更加入暂存区。
- `git commit ...`：创建提交记录。
- `git branch -M main`：把当前分支统一命名为 `main`。
- `git remote remove/add origin`：重设远端地址，避免旧地址冲突。
- `git push -u origin main`：把代码推到 GitHub，并设置默认上游分支。

## 2. 打包大文件（数据/权重/日志）

### 2.1 创建打包输出目录
```bash
mkdir -p /shared/lw/transfer_pkg
```
解释：创建迁移包输出目录，避免打包文件散落在项目目录。

### 2.2 打包（按需增减目录）
```bash
tar -cf /shared/lw/transfer_pkg/ivideogpt_assets.tar \
  work_dirs \
  log_vqgan \
  log_trm \
  pretrained_models
```
解释：把这几个大目录打成一个 tar 包，便于上传和跨机恢复。

### 2.3 计算校验和
```bash
sha256sum /shared/lw/transfer_pkg/ivideogpt_assets.tar > /shared/lw/transfer_pkg/ivideogpt_assets.tar.sha256
```
解释：生成校验文件，下载后可验证文件是否损坏。

## 3. 上传大文件到 ModelScope（推荐：新建一个 assets 仓库）

### 3.1 克隆你的 ModelScope 资产仓库
```bash
cd /shared/lw
git clone https://www.modelscope.cn/models/<namespace>/<assets-repo>.git modelscope_assets
```
解释：把 ModelScope 仓库拉到本地目录 `modelscope_assets`。

### 3.2 复制打包文件并提交
```bash
cp /shared/lw/transfer_pkg/ivideogpt_assets.tar /shared/lw/modelscope_assets/
cp /shared/lw/transfer_pkg/ivideogpt_assets.tar.sha256 /shared/lw/modelscope_assets/
cd /shared/lw/modelscope_assets
git add ivideogpt_assets.tar ivideogpt_assets.tar.sha256
git commit -m "upload ivideogpt assets package"
git push
```
解释：
- `cp`：把包和校验文件放进 ModelScope 仓库目录。
- `git add/commit/push`：提交并上传到 ModelScope。

## 4. 在新服务器恢复环境

### 4.1 拉代码（GitHub）
```bash
cd /data/liwan
git clone <你的GitHub仓库地址> iVideoGPT
cd iVideoGPT
```
解释：把代码仓库克隆到新机器。

### 4.2 拉大文件包（ModelScope）
```bash
cd /shared/lw
git clone https://www.modelscope.cn/models/<namespace>/<assets-repo>.git modelscope_assets
```
解释：把你上传的大文件仓库拉到新机器。

### 4.3 校验并解包
```bash
cd /shared/lw/modelscope_assets
sha256sum -c ivideogpt_assets.tar.sha256

tar -xf ivideogpt_assets.tar -C /data/liwan/iVideoGPT
```
解释：
- `sha256sum -c`：校验 tar 包完整性。
- `tar -xf ... -C`：把大文件目录恢复到项目根目录。

## 5. 快速自检

```bash
cd /data/liwan/iVideoGPT
ls work_dirs log_vqgan log_trm pretrained_models
```
解释：确认关键目录已恢复。

## 6. 常见问题

### 6.1 推送时报文件过大
说明仍有大文件被 Git 跟踪。执行：
```bash
git rm -r --cached <大文件或目录>
git add .gitignore
git commit -m "remove large files from git tracking"
git push
```
解释：从 Git 历史后的新提交中移除跟踪，再推送。

### 6.2 只想迁移部分大目录
把第 2.2 节 `tar` 命令中的目录改成你需要的子集即可。

### 6.3 换服务器后路径不一致
以新服务器实际路径替换命令中的 `/data/liwan/...` 和 `/shared/lw/...`。
