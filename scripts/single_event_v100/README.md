# 当前流程

代码已统一放入 [population_workflow](population_workflow/README.md)。

**要从参数采样运行到降噪、画图、三组参数估计：**

```bash
cd population_workflow
python run_all.py
```

参数直接修改各脚本顶部。新结果默认保存到 `population_workflow/runs/multi_event_isolated/`，与终端工作目录无关。

服务器更新时上传整个 `population_workflow` 文件夹；保留 `scripts` 下的采样脚本、`utils`、`gwfast`、`O4_mock.txt` 和模型权重。具体依赖见流程说明。
