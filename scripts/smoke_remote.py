"""Send one configured Chat Completions request through the story Agent."""

import sys
from dataclasses import replace

from novel.agent import Agent, Session
from novel.config import load_config
from novel.llm import ModelError, RemoteLLM
from novel.memory import Vectorizer
from novel.state import load_worlds


def main() -> int:
    config = load_config()
    config = replace(config, timeout=min(config.timeout, 20), network_retries=0, repair_retries=0)
    try:
        model = RemoteLLM(config)
    except ModelError as error:
        print(str(error), file=sys.stderr)
        return 2

    world = load_worlds()["castle"]
    session = Session.start(world, "lead")
    agent = Agent(model, config, Vectorizer())
    # Benchmark mode leaves any missing model dialogue visible instead of filling it from the world.
    result = agent.play(world, session, "向艾琳打个招呼，请她用一句话回应。", selected="talk", benchmark=True)
    if result.model_error:
        print(result.model_error, file=sys.stderr)
        return 1
    if not result.accepted:
        print("已收到模型内容，Agent 校验未通过。", file=sys.stderr)
        return 1
    if not result.dialogue:
        print("Agent 校验通过，模型台词为空。", file=sys.stderr)
        return 1

    print(f"收到模型回复，Agent 已解析并接受对话。请求次数 {result.attempts}，耗时 {result.elapsed_ms:.0f} ms。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
