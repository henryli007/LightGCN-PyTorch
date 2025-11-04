兼容性改动说明

目标：在不升级系统环境（例如不更改 PyTorch 等包版本）的条件下，修改代码以提高对新旧 PyTorch 版本的兼容性，保留原始算法和实现思路。

已做的改动（低风险）：

- 使用 torch.sparse_coo_tensor 替代已弃用或不稳定的构造器（如 torch.sparse.FloatTensor / torch.sparse.IntTensor）。
  - 影响文件：`code/dataloader.py`（LastFM、Loader 的稀疏构建），`code/model.py`（LightGCN 的稀疏 dropout 构造）。
- 使用 `torch.from_numpy(...).long()` / `.float()` 或 `torch.LongTensor`/`torch.FloatTensor` 构造索引和值，避免 `torch.Tensor(...).long()` 产生的不确定行为。
- 保持所有算法逻辑不变（仅替换稀疏张量构造与索引/数据的类型处理）。

为何改动：

- 不同 PyTorch 版本对稀疏张量的构造 API 有一定差异，`torch.sparse_coo_tensor` 是更稳定、跨版本兼容性更好的构造方法。这样改能减少在新环境（或不同补丁版本）中运行失败的风险。

验证：

- 对修改过的文件执行了 `python -m py_compile`，确认没有语法错误。

后续建议：

- 做一次实际的短流程运行（例如导入项目并执行一个 epoch 的训练或数据加载），以验证运行时行为在目标环境中正常。由于 `code` 中的模块在导入时可能触发命令行参数解析（`parse_args`），建议在运行前将命令行参数设置为合适的默认值或使用 `--help` 样例运行。
- 若仍使用非常新的 PyTorch（>1.10+）或非常旧的（<1.4），可能还需进一步小改动；我可以根据实际运行错误再做迭代修复。

如需，我可以：
- 运行一次最小的实际导入/训练验证（需要你确认当前 Python 环境/torch 版本，或允许在当前环境中运行）。
- 将更多兼容性封装为辅助函数来统一处理稀疏构造，便于后续维护。

如果你同意，我下一步会：
1) 在仓库中添加这份 `COMPATIBILITY.md`（已完成）。
2) 运行一个短的导入/编译/小训练流程来验证运行时（需要你允许我在当前环境中执行）。
