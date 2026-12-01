"""4359c37的独立分析适配层；不改写上游源码或模块全局绑定。"""

from deburring_re.adapters.upstream.baseline import verify_upstream_baseline

__all__ = ["verify_upstream_baseline"]
