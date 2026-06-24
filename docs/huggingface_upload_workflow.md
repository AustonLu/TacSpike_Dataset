# Hugging Face 发布与上传流程

## 当前结论

`fics` 登录节点和 `makkapakka03` 计算节点目前都不能直接访问 Hugging Face。

已实测命令：

```bash
curl -I -L --connect-timeout 10 --max-time 20 https://huggingface.co
curl -4 -I -L --connect-timeout 10 --max-time 20 https://huggingface.co
```

结果：

- 默认访问会尝试连接异常 IPv6 地址并失败。
- 强制 IPv4 后仍然连接超时。
- `getent ahosts huggingface.co` 在 fics/makkapakka03 上解析到的地址异常，因此不能依赖集群直接 `hf upload`。

## 推荐发布方式

由于集群不能直接访问 Hugging Face，推荐使用一台能够访问 Hugging Face 的机器作为上传端。上传端可以是本地 Windows、实验室跳板机，或者管理员提供代理后的服务器。

当前远程发布包路径：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready/tacspike-slip-detection-1khz-v1.0.0
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready/tacspike-marker-displacement-1khz-v1.0.0
```

## 方式一：同步到本地再上传

在本地选择一个有足够空间的位置，然后从 fics 拉取两个发布包：

```bash
scp -r fics:/lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready/tacspike-slip-detection-1khz-v1.0.0 /local/path/
scp -r fics:/lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready/tacspike-marker-displacement-1khz-v1.0.0 /local/path/
```

如果登录节点挂载 `/lamport/makkapakka` 不稳定，可以先在 `makkapakka03` 上把发布包打包到可从 fics 稳定访问的位置，或者让管理员修复登录节点挂载。

也可以从能运行 `tar` 的 Linux/macOS/WSL 终端直接流式拉取，不在远程额外落临时压缩包：

```bash
mkdir -p /local/path
cd /local/path

ssh fics "srun --partition=makkapakka --nodelist=makkapakka03 --ntasks=1 --cpus-per-task=1 --mem=2G --time=01:00:00 tar -C /lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready -cf - tacspike-slip-detection-1khz-v1.0.0" | tar -xf -

ssh fics "srun --partition=makkapakka --nodelist=makkapakka03 --ntasks=1 --cpus-per-task=1 --mem=2G --time=01:00:00 tar -C /lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready -cf - tacspike-marker-displacement-1khz-v1.0.0" | tar -xf -
```

如果使用 Windows，建议在 WSL 或 Git Bash 中执行上述流式命令，避免旧版 PowerShell 对二进制管道处理不一致。

本地安装 Hugging Face CLI：

```bash
python -m pip install -U "huggingface_hub[hf_xet]"
hf auth login
```

创建两个 dataset repo：

```bash
hf repo create AustonLu/tacspike-slip-detection-1khz --type dataset
hf repo create AustonLu/tacspike-marker-displacement-1khz --type dataset
```

上传：

```bash
hf upload AustonLu/tacspike-slip-detection-1khz /local/path/tacspike-slip-detection-1khz-v1.0.0 . --repo-type dataset
hf upload AustonLu/tacspike-marker-displacement-1khz /local/path/tacspike-marker-displacement-1khz-v1.0.0 . --repo-type dataset
```

## 方式二：使用代理后从集群直接上传

如果管理员提供 HTTP/HTTPS 代理，可以在 `makkapakka03` 上设置：

```bash
export http_proxy=http://proxy.example.com:port
export https_proxy=http://proxy.example.com:port
export HF_HOME=/capsule/home/jiajunlu/work/TacSpike_Dataset/.hf_home
export HF_XET_CACHE=/capsule/home/jiajunlu/work/TacSpike_Dataset/.hf_xet_cache
export HF_XET_HIGH_PERFORMANCE=1
```

然后测试：

```bash
curl -I -L https://huggingface.co
hf auth login
```

测试通过后再执行上传命令。

## 上传后检查

每个 repo 上传后需要检查：

- Hugging Face 页面是否正确显示 `README.md` dataset card。
- `Files and versions` 中是否包含 `sequences/train`、`sequences/val`、`sequences/test`。
- `SHA256SUMS.txt`、`metadata.json`、`CITATION.cff`、`DATA_LICENSE` 是否存在。
- 本地重新下载少量文件后能运行 `examples/inspect_h5_schema.py`。

## 许可注意

两个 dataset 均应使用 `license: other`，不要在原始数据许可确认前标成 MIT、Apache、CC-BY 或 CC0。dataset card、`DATA_LICENSE` 和 `CITATION.cff` 已经按这一原则生成。
