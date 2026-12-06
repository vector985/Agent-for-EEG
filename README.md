# Agent4EEG

Agent4EEG 是本地 EEG 分析工作台。对话绑定 EEG 文件夹，支持记录浏览、信号质控、频段功率、事件相关电位、时频分析、功能连接和侧化指标。可使用内置合成工作区体验。

## 快速开始

需要 Python 3.10+ 和 Node.js 22.15+。

```bash
python -m pip install -e ".[web]"
npm run build
python -m eeg_agent.web
```

启动后打开 [本地工作台](http://127.0.0.1:8765/)。最新代码见 [main 分支](https://github.com/vector985/Agent-for-EEG/tree/main)。

[MIT 许可证](LICENSE)
