"""vLLM 0.11 worker hook: install BlockTT before memory profiling and graphs."""

from vllm.v1.worker.gpu_worker import Worker

from . import vllm as integration


class BlockTTWorker(Worker):
    def load_model(self):
        super().load_model()
        sources = integration._pending_sources
        if sources is None:
            raise RuntimeError("BlockTT worker requires create_blocktt_llm and in-process V1")
        integration._install(self.get_model(), sources)
