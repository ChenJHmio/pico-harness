# SQLite 记忆的作用域、来源与有效性

本次是长期记忆改造的第一步：保留四种 category 和已有 BM25/Embedding，增加作用域、来源、
有效性状态及独立的关键约定加载入口。没有增加自动任务总结、经验提升、Reranker 或 Skill 生成。

## 日常使用

选择 SQLite 后端后，用户明确表达的偏好会作为当前项目的持久约定：

```text
以后先沟通方案再修改代码
偏好：回复语言=中文
长期约定：改完代码必须说明验证结果
```

下一会话即使问“修一下 README”，这些约定也会通过独立入口进入 `# Memory`，无需查询命中。
`项目约定：测试命令=pytest` 仍是可检索的一般事实；如需稳定加载，可使用 `长期约定：` 或由应用显式设置 pinned。
普通聊天、assistant 和 tool 输出仍不自动写入事实库。

默认关键约定正文预算为 512 个本地估算 token、最多 8 条。超限写入会报 `PersistentMemoryBudgetError` 并回滚本次记忆事务，
旧约定继续存在；不会静默截断或丢弃。降低配置导致已有约定超限时，读取也明确报错。
相关 Session 可能已经按 Runtime 原有顺序保存，记忆事务失败不回滚 Session。

```json
{
  "plugins": {
    "config": {
      "sqlite": {
        "persistent_max_tokens": 512,
        "persistent_max_items": 8,
        "recall_max_tokens": 1500
      }
    }
  }
}
```

检索正文预算与关键约定预算分开。两个数字均不包含标题、不可信包装或 Host 的 user.md，
不能当作整个 Provider 请求的窗口保证。写入偏好自动 pinned；应用可传 `pinned=False` 改为按需召回。

## 应用侧 API

`remember()` 仍由受信应用调用，新增元数据没有注册成模型可任意调用的写记忆工具。
自然语言 store() 默认写当前项目范围，不从模型生成的字段推导用户身份或跨项目权限。

```python
# 配置的同一用户、同一共享 SQLite 文件内，可跨项目使用。
await backend.remember(
    "回复语言=中文", category="preference", key="回复语言", scope="user"
)

# 项目范围是默认值；文件正文变化后需要重新核对。
memory_id = await backend.remember(
    "测试命令=pytest -q", category="convention", key="测试命令",
    source_path="pyproject.toml"
)

# 只在 Host 当前工作目录位于 src/api 或其下级时可见。
await backend.remember(
    "测试命令=pytest tests/api", category="convention", key="测试命令",
    scope="directory", scope_path="src/api"
)

# 短期仍需跨会话保留的事实，可指定带时区的失效时间。
await backend.remember(
    "部署环境=临时测试环境", key="部署环境", expires_at="2030-01-01T00:00:00+00:00"
)

await backend.inspect(memory_id)  # 查看原文、来源、hash、修订和状态
await backend.forget(memory_id)   # 软删除，保留历史与来源
```

## 作用域与覆盖

支持 user、project、directory。对于相同标准化 fact_key，目录范围优先于项目，项目优先于用户范围；
嵌套目录选择更具体的路径。覆盖在关键词/向量相关性排序之前执行，不能因为广域旧值更匹配查询就重新把它召回。
同一作用域内，换 category 标签不会再形成两个同键有效值；新修订替代旧修订。
字段别名仍仅用于查询，不自动把不同 fact_key 合并成同一个属性。

需要复核或过期的本地覆盖项仍阻止广域值自动复活。应用可以重新明确写入本地值，
或者 forget 本地覆盖项以恢复继承。忘记、过期、待复核不是同一种状态。

范围覆盖只决定记忆数据的可见性，不改变用户、系统或项目指令的优先级，也不授予工具权限。
所有返回记忆继续通过 recalled-memory 不可信边界渲染。

默认数据库仍放在各项目 state 目录中。`scope="user"` 不会自动扫描或合并其它项目数据库；
跨项目使用它，必须显式配置相同 database 文件和可信 memory.user_id。
不同用户即使共享文件也互相隔离。memory.user_id 仍来自部署配置，不自动等于飞书 sender_id。

目录范围依据 Host 明确提供的工作目录。普通 Host 在进程 cwd 位于 workspace 内时使用它，否则使用 workspace 本身。
直接构造后端可以传 `workspace=repo_root, cwd=repo_root / "src"`。
目录作用域当前不从自然语言请求猜测，也不会因一次 Shell 的 `cd` 自动改变。
本次保留原有 project_id 派生规则，没有自动合并 linked worktree 或不同路径下的仓库副本。

## 来源与状态

新增来源包括 user_declared、repository_file、legacy。既有 Session ID、消息 hash 与来源记录继续保留。
文件关联事实存储 workspace-relative 路径、SHA-256 和最近检查时间；用户范围不允许绑定某一项目的文件。
来源路径不得越过 Host workspace，读取时再次核对符号链接解析后的边界。

每次召回和关键约定读取前检查有效性：

- 关联文件内容改变、消失或越界：标为 needs_review，停止召回。
- 超过 expires_at：标为 expired，停止召回。
- 被同键新修订替代：标为 superseded。
- 被显式忘记：标为 forgotten。
- 通过上述可用性条件的当前修订：active。

全文 hash 检查可识别大小和 mtime 相同的内容变化。文件后来恢复原样也不会自动清除 needs_review；
应用需要读取当前依据后，调用 remember() 明确重写事实，形成新修订。
不删除旧原文、来源和向量。检索、向量索引、关键约定三条路径共用有效性与作用域约束。

文件 hash 只能说明依据是否变化，不证明自然语言事实必然正确。因此 Memory.metadata 中 verified 仍为 false。
当前也不会根据 read_file 或测试输出自动生成 file-backed 事实，需要受信应用提供 source_path。
有效来源检查会读取关联文件并更新检查时间，带来额外 I/O；尚未实现文件监听或 hash 缓存。

## Context 接线与兼容

原有五方法 MemoryBackend 协议不变。新增可选 PersistentMemoryBackend 协议：

```python
await backend.persistent_memories(user_id="alice")
```

MemorySegmentBuilder 对支持它的后端，先取关键约定，再按当前问题调用 recall()，按 ID 去重后统一渲染。
metadata 中 memory_hits 是总命中数，memory_persistent_hits 单独记录约定条数。
未实现扩展的 Myna 或其它后端继续使用原有路径。

当前仍保留独立的 Host user.md 和 episodes.md；未自动导入或双向同步，手工规则文件和 Skills 也没有被复制成数据库事实。
如多处维护同一约定，应明确其唯一来源，本次不执行语义冲突猜测或自动覆盖人工规则。

## 数据库迁移与验证

schema 从 1 迁移到 2，在 SQLite 写事务内补列并更新索引，保留事实 UID、原文和来源。
旧记录默认项目范围、legacy 来源、不自动 pinned；需要稳定加载的旧记录可由应用明确重写为 pinned。
旧库同键跨 category 的多个有效值，保留 ID 最新者为当前值，其余保留为已替代历史。
未知更高 schema 版本拒绝打开；旧版本程序不能直接打开升级后的数据库。

测试入口为 tests/test_sqlite_memory_governance.py，固定治理场景脚本为 scripts/sqlite_memory_governance_eval.py。
它们验证行为契约，不代表生成模型任务成功率。真实 Embedding 与原有查询回归继续单独评测。
