import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.knowledge_base import KnowledgeBaseService


def main() -> None:
    kb = KnowledgeBaseService()
    kb.bootstrap()
    print("初始化完成：Houdini 本地量化知识库已生成。")


if __name__ == "__main__":
    main()
