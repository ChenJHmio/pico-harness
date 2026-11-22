# SQLite 长期记忆后端

这是随 Pico 源码提供的本地记忆插件，通过现有 MemoryBackend 协议接入。
默认使用 Python 标准库 sqlite3 和 SQLite FTS5，不调用外部服务或 LLM。
可选安装并开启本地 embedding，以增加语义召回；默认关闭，详见 `docs/sqlite-memory-embeddings.md`。
作用域、来源检查、失效状态与关键约定加载已实现，详见 `docs/sqlite-memory-governance.md`。
插件发现只读 Manifest；只有选择该后端并启动后，才创建数据库。

## 启用

将下面配置合并到自己正在使用的 Pico config.json 中，保留已有 Provider 等设置：

```json
{
  "memory": {
    "backend": "sqlite",
    "user_id": "default",
    "memory_top_k": 5
  },
  "plugins": {
    "config": {
      "sqlite": {
        "recall_max_tokens": 1500,
        "max_fact_chars": 2000,
        "max_facts_per_store": 32
      }
    }
  }
}
```

完整的记忆配置样例是 `examples/sqlite-memory.json`；它不包含真实模型凭据。
插件 ID 和后端贡献名均为 `sqlite`。注册可用不等于被选中，当前原有配置默认值仍是 `myna`。
通过 memory.backend 明确选择 sqlite，不需要安装 Myna，也没有迁移或删除已有数据。
设为 null 则沿用 Pico 关闭隐式记忆的语义。

## 数据位置与隔离

默认数据库：`<Runtime state>/user_memory/sqlite/memory.db`。
前台默认状态目录位于 Pico Home 的项目状态目录；显式 workspace/服务模式遵循 Runtime 已有 state 规则。
Host 通过 ServiceLocator 提供 state 和配置中的 memory.user_id，避免后端把源码目录误当状态目录。
直接构造插件且未提供 state 时，工厂使用 get_project_state_dir(workspace)。

可在插件配置中设置 database；相对路径相对于 state，绝对路径则使用指定文件。
即使多个项目共享一个 SQLite 文件，所有写入、召回和软删除也过滤用户 ID 与项目 ID。
项目 ID 由 Host 提供的工作目录路径派生，不从模型或聊天文本提取。

memory.user_id 是部署配置，不会自动取飞书 sender_id。多用户部署应明确绑定身份或隔离 Runtime。
当前实现用户轨道；agent_id 轨道和不匹配用户的召回返回空列表。

## 哪些内容会自动写入

store() 接收每 Turn 清理后的消息，但只从 user 角色中识别明确的记忆表达：

```text
请记住：我希望回答更简洁
以后先讨论方案再修改代码
偏好：回复语言=中文
项目约定：测试命令=pytest
设计决策：存储后端=SQLite
Remember: repository=example
Preference: language=Python
```

按行和中文句末符分段，忽略代码围栏和 Markdown 引用行。
普通对话、assistant 推测、tool 输出不会自动提升为事实。这是保守规则，不是任意自然语言语义识别器。
事实标记为用户提供且未验证；后续 Context 渲染仍使用 Pico 的 recalled-memory 不可信边界。
来源记录为原会话 ID 和消息文本哈希，没有编造全局消息 ID。

这份 SQLite 数据库不保存全部会话，也不复制工具正文；Session 和工具结果存储继续分别承担这些职责。
SQLite 后端不会自动更新 user.md，本地资料仍由原有机制管理。

## 去重、更新和忘记

同一用户和作用域内，重复事实按规范化文本及来源/有效期/pinned 策略去重。相同事实来自新会话时，追加来源证据。
同键更新不再因 category 标签不同而形成两个当前值；新数据库 schema 为 2，旧库启动时事务迁移。
具有明确 key=value 的事实使用键识别更新，例如：

```text
偏好：回复语言=中文
偏好：回复语言=英文
```

第二次写入让旧版本失效，只召回新版本；旧内容、来源及替代关系留在数据库。
没有明确键的不同表述不会猜测为同一个事实，也不会做语义冲突解决。

应用代码还可以使用显式 API：

```python
memory_id = await backend.remember(
    "回复语言=中文", category="preference", key="回复语言", source_session="cli:example"
)
await backend.forget(memory_id)
```

forget 是有作用域的软删除，保留历史证据。以上是应用 API，未另外注册面向模型的记忆修改工具。

## 检索与预算

每轮 Context 按当前请求调用 recall()，返回统一 Memory 对象并注入 # Memory。
显式偏好和长期约定还通过独立入口稳定加载，默认最多 8 条、正文 512 个估算 token；不依赖查询命中。
这部分与下述 1500-token 检索预算分开，统一渲染时按 ID 去重。配置下调或写入超限会明确报错，不静默丢弃约定。
检索先过滤已失效和其他用户/项目记录，再按下列顺序合并候选：

1. 明确 fact_key 精确命中，包括“我的某个键是什么”等有限问法。
2. 维护的小型字段别名表命中，如“回答用什么语言”映射到“回复语言”相关键。
3. FTS5 使用英文/代码词、中文双字词元和有界扩展词召回，结合 BM25 与词覆盖排序。

内置别名覆盖回复语言、测试命令、代码修改前流程、回答风格、包管理器和数据库后端。
别名只用于查询，不改写原文、fact_key、来源或已有修订关系。不同键不会因别名自动合并。
并列问题分别计算残留搜索词覆盖；普通 FTS 候选至少覆盖 60%，减少偶然一个双字词的误匹配。
工作流类无键事实另外要求至少命中两个维护的领域锚词。
当问题明确涉及密码、密钥、端口、地址、原理或实现时，候选也必须涉及相应属性，避免以主题相关代替答案相关。
这些都是有限规则，不能代替完整的意图理解或保证任意自然语言都能命中。

候选池有界扩大后去重、排序，再按最终 top_k 和预算选取；过长事实被跳过后，可以继续尝试后面的候选。
每条命中 metadata 带 retrieval_method 和 query_groups，便于检查它来自精确键、别名还是 FTS。
新增 active_key_lookup 为兼容的附加索引，旧数据库启动时自动补建，不迁移或重写事实。
以上描述的是默认词法和规则路径。可选 embedding 路径增加余弦检索与 RRF 融合，不包含模型重排，
也不能保证“登录失败”匹配“身份验证未通过”之类任意语义改写。
返回 score 表示当前命中列表的相对顺序，不是事实可信度或概率。

默认最多请求 5 条，命中文字合计预算默认 1500 个 Pico 本地估算 token。
超过预算的整条事实会被跳过，避免截断“不要”等关键限定；不把事实强行截成半句。
这个预算不包含外层 Memory 标题、不可信包装或 user.md，也不是整个 Provider 请求窗口保证。

## 持久化与失败

数据库使用 WAL、FULL 同步及写事务；更新事实、来源和 FTS 索引在同一事务提交。
多实例用 SQLite 锁与 busy timeout 协调；初始化使用相邻锁文件。
操作在工作线程运行；取消时等待工作线程结束再释放生命周期锁，避免 stop 后仍有后台提交。
start/stop 可重复调用；未知新 schema 版本拒绝打开。
缺少 FTS5 的 SQLite 构建会在启动时明确失败，不会冒充一个有效但没有记忆的后端。
写入失败向 Host 传播，遵循现有“Session 已保存不回滚，但索引失败必须可见”的语义。

数据库保留偏好等明文事实，没有自动遗忘、容量配额或加密。soft-delete 不是物理擦除。
不应把该后端当作任意文档知识库、完整会话恢复系统或经过验证的真实模型记忆质量结论。

## 验证

`tests/test_sqlite_memory_backend.py` 覆盖协议、显式提取、中文/英文召回、去重与修订、
重开、用户/项目隔离、并发写入、事务回滚、召回预算、取消收敛、插件工厂与真实 Runtime 接线。
Runtime 测试在第一轮写入偏好，关闭后重新创建 Runtime，在另一会话发起请求，并检查实际 Provider 请求中的 # Memory。
测试的模型由脚本 Provider 替代，不产生真实模型调用费用，也不证明所有自然语言问题都能正确召回。
`tests/test_sqlite_memory_retrieval.py` 补充别名、属性错配、精确键排序、否定原文、作用域和索引兼容测试。
固定题集位于 benchmarks/sqlite_memory_retrieval_cases.json；对照结果只反映该小型设计题集，不是独立语义基准或真实任务成功率。
向量协议、持久化、作用域、修复、取消和融合测试位于 `tests/test_sqlite_memory_embedding.py`。
作用域覆盖、文件变化、到期、关键约定预算及 schema 1 迁移测试位于 `tests/test_sqlite_memory_governance.py`。
真实 CPU embedding 的可复现脚本为 `scripts/sqlite_memory_embedding_eval.py`，不调用生成式 LLM。
