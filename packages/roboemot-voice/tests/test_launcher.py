"""The guided start: how speech and the language model share the GPU, chosen from its memory."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "launcher"))
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
import roboemot  # noqa: E402


def args(**given):
    return SimpleNamespace(**{"hearing": None, "gpu_layers": None, "yes": True, **given})


class Silent:
    can_ask = False


class SetupsTest(unittest.TestCase):
    def test_12_gb_keeps_the_model_on_the_gpu_and_offers_accurate_hearing(self):
        first, second = llm.setups(12282)
        self.assertEqual((first.asr, first.gpu_layers), (llm.SMALL, llm.ALL))
        self.assertEqual((second.asr, second.gpu_layers), (llm.MEDIUM, 0))

    def test_16_gb_has_room_for_everything(self):
        self.assertEqual((llm.setups(16376)[0].asr, llm.setups(16376)[0].gpu_layers), (llm.MEDIUM, llm.ALL))

    def test_small_cards_keep_the_model_in_ram(self):
        for total in (6144, 8192, 10240):
            self.assertEqual([(s.asr, s.gpu_layers) for s in llm.setups(total)], [(llm.SMALL, 0)])

    def test_without_nvidia_nothing_changes(self):
        self.assertEqual([(s.asr, s.gpu_layers) for s in llm.setups(None)], [(llm.SMALL, llm.ALL)])

    def test_accurate_moves_the_model_to_ram_only_when_needed(self):
        self.assertEqual(llm.setup_for(llm.MEDIUM, 12282).gpu_layers, 0)
        self.assertEqual(llm.setup_for(llm.MEDIUM, 24564).gpu_layers, llm.ALL)
        self.assertEqual(llm.setup_for(llm.SMALL, 12282).gpu_layers, llm.ALL)


class AskTest(unittest.TestCase):
    def ask(self, total=12282, free=9000, env=None, studio=True, **given):
        with mock.patch.object(llm, "total_gpu_mb", return_value=total), \
                mock.patch.object(llm, "free_gpu_mb", return_value=free), \
                mock.patch.dict(os.environ, env or {}, clear=False):
            for name in ("ASR_MODEL", "HEARING"):
                if name not in (env or {}):
                    os.environ.pop(name, None)
            return roboemot.ask_hearing(Silent(), args(**given), studio=studio)

    def test_suggestion_without_questions(self):
        s = self.ask()
        self.assertEqual((s.asr, s.gpu_layers), (llm.SMALL, llm.ALL))

    def test_flag_wins(self):
        s = self.ask(hearing="accurate", env={"HEARING": "fast"})
        self.assertEqual((s.asr, s.gpu_layers), (llm.MEDIUM, 0))

    def test_environment(self):
        self.assertEqual(self.ask(env={"HEARING": "accurate"}).asr, llm.MEDIUM)
        self.assertEqual(self.ask(env={"ASR_MODEL": "me/my-asr"}).asr, "me/my-asr")
        with self.assertRaises(roboemot.TermError):
            self.ask(env={"HEARING": "loud"})

    def test_gpu_layers_flag_keeps_its_say(self):
        self.assertEqual(self.ask(hearing="accurate", gpu_layers=20).gpu_layers, 20)

    def test_another_server_goes_by_free_memory(self):
        self.assertEqual(self.ask(studio=False, free=11000).asr, llm.MEDIUM)
        self.assertEqual(self.ask(studio=False, free=8500).asr, llm.SMALL)


class StudioTest(unittest.TestCase):
    STATUS = {"model_identifier": llm.MODEL, "gguf_variant": llm.VARIANT, "is_vision": True, "disable_vision": False,
              "gpu_memory_mode": "manual", "n_cpu_moe": 99, "n_moe_layers": 30, "context_length": llm.CONTEXT}

    def test_ready_matches_the_chosen_placement(self):
        for loaded, wanted, ready in ((0, 0, True), (99, 0, False), (99, 99, True), (0, None, True), (99, None, True)):
            studio = llm.Studio("http://x", "k", wanted)
            studio.status = {**self.STATUS, "gpu_layers": loaded}
            self.assertEqual(studio.ready(), ready, (loaded, wanted))


if __name__ == "__main__":
    unittest.main()
