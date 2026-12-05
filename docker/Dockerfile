FROM docker.m.daocloud.io/library/python:3.11-slim

WORKDIR /workspace

RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    pytest numpy

# 默认非 root 用户运行，进一步收紧容器内权限
RUN useradd -m sandbox && chown -R sandbox:sandbox /workspace
USER sandbox

CMD ["bash"]
